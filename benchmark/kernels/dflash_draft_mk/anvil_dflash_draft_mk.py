"""Anvil v2 benchmark for Muse Spark DFlash2 speculative decoding Pallas fusion (TP8 on 2x2x1).

Measures Stage 0 baseline and hardware probes, plus pluggable arms for Phase 1 kernels:
  arm=0   Today's origin/main full draft side in JAX (kv_write + draft_fwd, named scopes).
  arm=12  Today's origin/main draft forward only (5 layers + head + top-16 + selector proj).
  arm=13  Today's origin/main draft KV write only (fc + AR + norm + 5x QKV + kv_fused_rope_write).
  arm=1   K3 standalone fp8_head_topk (sglang_tpu.kernels.fp8_head_topk).
  arm=2   K2 untiled draft block megakernel (R <= 32, b <= 8).
  arm=3   K2 row-tiled + conv-sliced draft block megakernel (R <= 64, b <= 16).
  arm=4   K1 fused draft KV writer (sglang_tpu.megakernels.dflash_megakernel.kv_writer).
  arm=5   K1 + K2 full draft side.
  arm=10  HBM stream ceiling probe on 209.7 MB [8192, 25600] fp8 lm_head (4 parallel DMAs).
  arm=101 HBM stream ceiling probe (1 DMA).
  arm=102 HBM stream ceiling probe (2 parallel DMAs).
  arm=104 HBM stream ceiling probe (4 parallel DMAs, alias of arm=10).
  arm=11  In-kernel Coll reduction probe (11 rounds: gather_few for R <= 8, RS+AG for R > 8).
  arm=110 In-kernel Coll reduction probe (11 rounds: RS+AG for all R, compares vs gather_few).

Cache / cold-read rationale (.claude/rules/kernel-benchmark.md):
  Per-rank fp8 weights total ~970 MB (~15x the 64 MiB TPUv7x VMEM capacity; lm_head alone is
  209.7 MB = 3.3x VMEM), so weights are re-streamed cold from HBM on every decode step just as
  in serving. Draft SWA KV pools allocate distinct pages per request across 5 layers (~178 MB
  total), and all weights, activations, and KV buffers are explicitly hash-seeded to non-zero
  pseudo-normal values so top-k selection and attention weights never collapse.

Usage (on cdk-vm):
  export PATH="$HOME/.local/bin:$PATH" ANVIL_USER=kaimaeda
  anvil sweep check --script benchmark/kernels/dflash_draft_mk/anvil_dflash_draft_mk.py \\
      --checkout ~/wt-muse-dflash-pallas
  anvil sweep create --script benchmark/kernels/dflash_draft_mk/anvil_dflash_draft_mk.py \\
      --checkout ~/wt-muse-dflash-pallas --llo all
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from anvil.agent_sdk.lib import (
    Bucket,
    JaxBenchCase,
    Unsupported,
    bucket_param,
    run_param,
)
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

TOPOLOGY = "2x2x1"
SOURCE = {
    "repo": "sglang",
    "branch": "main",
    "commit": "073578b59efd00585c32feb7fe3f8e492450bb13",
}

# Muse Spark Open DFlash2 geometry (TP8 on 4-chip TPUv7x 2x2x1).
TP = 8
N_LAYERS = 5
HIDDEN = 8192
Q_HEADS = 8  # 64 / 8
KV_HEADS = 1  # 8 / 8
HEAD_DIM = 128
QKV_LOCAL = (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM  # 1280
O_IN_LOCAL = Q_HEADS * HEAD_DIM  # 1024
INTER_LOCAL = 3584  # 28672 / 8
GATE_UP_LOCAL = 2 * INTER_LOCAL  # 7168
FC_IN_LOCAL = 5120  # 40960 / 8
CONV_TAPS = 2
CONV_GROUPS = 512
CONV_GROUP_SIZE = 16
CONV_PROJ_OUT = 2 * CONV_TAPS * CONV_GROUPS  # 2048
BLOCK_SIZE = 4
GAMMA = 3
VOCAB_SIZE = 202048
V_LOCAL = VOCAB_SIZE // TP  # 25256
HEAD_TILE_N = 512
V_PAD = -(-V_LOCAL // HEAD_TILE_N) * HEAD_TILE_N  # 25600 (50 tiles of 512)
TOP_K = 16
SELECTOR_RANK = 256
PAGE_SIZE = 256
SWA_WINDOW = 2048
MAX_PAGES_PER_REQ = 10  # 2560 tokens >= 2048 + 4
MAX_BATCH = 16
NUM_KV_PAGES = MAX_BATCH * MAX_PAGES_PER_REQ + 16  # 176 pages/layer
KV_PACKING = 4  # fp8_e4m3fn packing = 32 / 8
KV_HEADS_PACKED = 1  # ceil(2 * 1 / 4) = 1
RMS_EPS = 1e-5
SM_SCALE = HEAD_DIM**-0.5
OUTPUT_MULTIPLIER = 0.1767766952966369
FINAL_LOGIT_SOFTCAPPING = 20.0
COLL_PROBE_ROUNDS = 11
COLL_PROBE_ID = 21
FP8 = jnp.float8_e4m3fn

_VALID_ARMS = frozenset({0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 101, 102, 104, 106, 110})
_VALID_BLOCK_SIZES = frozenset({4, 8})


@dataclass(frozen=True, order=True)
class DraftBucket(Bucket):
    """Parameter space for Muse Spark DFlash2 Pallas fusion benchmarking."""

    arm: int = bucket_param(
        "0=today full, 12=today draft_fwd, 13=today kv_write, 1=K3, 2=K2, 3=K2+slice, "
        "4=K1, 5=K1+K2, 10/101/102/104=HBM DMA probe, 11/110=Coll AR probe"
    )
    b: int = bucket_param(
        "requests per step (rows = block_size * b): 1..64 // block_size"
    )
    block_size: int = bucket_param("tokens per DFlash block: 4 or 8")
    numerics: int = bucket_param("0=timed outputs, 1=error and rank-parity metrics")
    swa: int = run_param("cached draft SWA KV tokens per request: 64, 512, 2048")

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.arm not in _VALID_ARMS:
            raise ValueError(f"Unknown arm={self.arm}; valid: {sorted(_VALID_ARMS)}")
        if self.block_size not in _VALID_BLOCK_SIZES:
            raise ValueError(
                f"block_size={self.block_size} must be in {sorted(_VALID_BLOCK_SIZES)}"
            )
        max_b = 64 // self.block_size
        if self.b < 1 or self.b > max_b:
            raise ValueError(
                f"b={self.b} out of range 1..{max_b} for block_size={self.block_size}"
            )
        if self.numerics not in (0, 1):
            raise ValueError(f"numerics={self.numerics} must be 0 or 1")

    @property
    def gamma(self) -> int:
        return self.block_size - 1

    @property
    def rows(self) -> int:
        return self.b * self.block_size


def _spec(
    mesh: jax.sharding.Mesh, per_device: tuple[int, ...], dtype: object
) -> jax.ShapeDtypeStruct:
    """Stack per-device tensors along dim 0 with P('model') sharding."""
    return jax.ShapeDtypeStruct(
        (TP * per_device[0], *per_device[1:]),
        dtype,
        sharding=NamedSharding(mesh, P("model")),
    )


def _hash(shape: tuple[int, ...], salt: int) -> jax.Array:
    """Fast deterministic uint32 PRNG (avoids slow threefry compilation over GBs)."""
    i = jnp.zeros(shape, jnp.uint32)
    for d in range(len(shape)):
        i = i * jnp.uint32(shape[d]) + jax.lax.broadcasted_iota(jnp.uint32, shape, d)
    x = i * jnp.uint32(2654435761) + jnp.uint32(salt * 40503 + 1)
    x = x ^ (x >> 15)
    x = x * jnp.uint32(2246822519)
    return x ^ (x >> 13)


def _normal(shape: tuple[int, ...], salt: int, std: float = 0.02) -> jax.Array:
    """Approximate N(0, std^2) via sum of 4 uniforms."""
    u = sum(
        (_hash(shape, salt * 7 + j) >> 8).astype(jnp.float32) / 2.0**23 - 1.0
        for j in range(4)
    )
    return u * (std * math.sqrt(0.75))


def _fp8_weight(shape: tuple[int, ...], salt: int) -> jax.Array:
    """Deterministic finite fp8_e4m3fn weights spanning realistic magnitude range."""
    # Scale to ~N(0, 64^2) so fp8 values use the dynamic range with scales ~1/448.
    w = jnp.clip(_normal(shape, salt, std=64.0), -400.0, 400.0)
    return w.astype(FP8)


def _fp8_scale(
    shape: tuple[int, ...], salt: int, live_cols: int | None = None
) -> jax.Array:
    u = (_hash(shape, salt) >> 8).astype(jnp.float32) / 2.0**24
    s = (0.5e-4 + 1.5e-4 * u).astype(jnp.float32)
    if live_cols is not None and shape[-1] > live_cols:
        idx = jnp.arange(shape[-1], dtype=jnp.int32)
        s = jnp.where(idx < live_cols, s, 0.0)
    return s


def _rmsnorm(x: jax.Array, w: jax.Array) -> jax.Array:
    xf = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + RMS_EPS)
    return (xf * inv).astype(jnp.bfloat16) * w.astype(jnp.bfloat16)


def _grouped_conv_jax(
    x: jax.Array, delta: jax.Array, base: jax.Array, block_size: int = BLOCK_SIZE
) -> jax.Array:
    """Exact JAX mirror of python/sglang/srt/models/dflash.py::_grouped_conv."""
    rows = x.shape[0]
    blocks = x.reshape(rows, CONV_GROUPS, CONV_GROUP_SIZE).astype(jnp.float32)
    coeffs = (
        base.astype(jnp.float32)[None, :, :, :] + delta.astype(jnp.float32)[..., None]
    )
    out = coeffs[:, 0] * blocks
    pos = jnp.arange(rows, dtype=jnp.int32) % block_size
    for tap in range(1, CONV_TAPS):
        shifted = jnp.concatenate(
            [
                jnp.zeros((tap, CONV_GROUPS, CONV_GROUP_SIZE), jnp.float32),
                blocks[:-tap],
            ],
            axis=0,
        )
        shifted = jnp.where((pos >= tap)[:, None, None], shifted, 0.0)
        out = out + coeffs[:, tap] * shifted
    return out.reshape(rows, HIDDEN).astype(jnp.bfloat16)


def _apply_neox_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Apply neox RoPE to [rows, heads, head_dim] using cos/sin [rows, 1, head_dim // 2]."""
    half = HEAD_DIM // 2
    x1, x2 = x[..., :half].astype(jnp.float32), x[..., half:].astype(jnp.float32)
    c, s = cos.astype(jnp.float32), sin.astype(jnp.float32)
    return jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1).astype(x.dtype)


def _fp8_head_jax_local(x: jax.Array, w8k: jax.Array, scale: jax.Array) -> jax.Array:
    """Exact mirror of sglang_tpu/fp8_lm_head.py::fp8_head_jax (avoids torch_tpu import)."""
    m, h = x.shape
    vp = w8k.shape[1]

    def logits_kernel(x_ref, w_ref, s_ref, o_ref):
        o_ref[...] = (
            jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
            * s_ref[...]
        )

    return pl.pallas_call(
        logits_kernel,
        grid=(vp // HEAD_TILE_N,),
        in_specs=[
            pl.BlockSpec((m, h), lambda j: (0, 0)),
            pl.BlockSpec((h, HEAD_TILE_N), lambda j: (0, j)),
            pl.BlockSpec((1, HEAD_TILE_N), lambda j: (0, j)),
        ],
        out_specs=pl.BlockSpec((m, HEAD_TILE_N), lambda j: (0, j)),
        out_shape=jax.ShapeDtypeStruct((m, vp), jnp.float32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=32 * 2**20
        ),
    )(x.astype(jnp.bfloat16), w8k, scale)


def _fp8_matmul_jax_local(x: jax.Array, w8k: jax.Array, scale: jax.Array) -> jax.Array:
    """Exact mirror of sglang_tpu/fp8_weight_linear.py::_fp8_matmul_jax."""
    m, k = x.shape
    np_ = w8k.shape[1]
    tn = 512 if np_ % 512 == 0 else (256 if np_ % 256 == 0 else 128)

    def matmul_kernel(x_ref, w_ref, s_ref, o_ref):
        o_ref[...] = (
            jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
            * s_ref[...]
        )

    return pl.pallas_call(
        matmul_kernel,
        grid=(np_ // tn,),
        in_specs=[
            pl.BlockSpec((m, k), lambda j: (0, 0)),
            pl.BlockSpec((k, tn), lambda j: (0, j)),
            pl.BlockSpec((1, tn), lambda j: (0, j)),
        ],
        out_specs=pl.BlockSpec((m, tn), lambda j: (0, j)),
        out_shape=jax.ShapeDtypeStruct((m, np_), jnp.float32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=32 * 2**20
        ),
    )(x.astype(jnp.bfloat16), w8k, scale)


def _transform_unary_logits(vals: jax.Array) -> jax.Array:
    """Muse Spark DFlash2 unary logit transform applied after global top-k."""
    v = vals.astype(jnp.float32) * jnp.float32(OUTPUT_MULTIPLIER)
    return jnp.tanh(v / jnp.float32(FINAL_LOGIT_SOFTCAPPING)) * jnp.float32(
        FINAL_LOGIT_SOFTCAPPING
    )


def _hbm_stream_probe(
    x: jax.Array, w8k: jax.Array, scale: jax.Array, *, n_dma: int
) -> jax.Array:
    """Stage 0 arm 10/101/102/104: multi-DMA HBM streaming ceiling on [8192, 25600] fp8.

    VMEM budget (TPUv7x = 64 MiB):
      ring_slots = max(2, 2 * n_dma) (<= 8 for n_dma=4)
      w_ring: [ring_slots, 8192, 512] fp8 = 4 MiB/slot -> <= 32.0 MiB (50% of VMEM)
      s_ring: [ring_slots, 1, 512] f32 -> 16 KiB
      x_vmem: [M_pad, 8192] bf16 -> <= 1.0 MiB
      acc:    [M_pad, 512] f32 -> <= 128 KiB
      Total <= 33.2 MiB, leaving > 30 MiB headroom.
    """
    m_raw, h = x.shape
    m = max(8, -(-m_raw // 8) * 8)
    if m > m_raw:
        x = jnp.pad(x, ((0, m - m_raw), (0, 0)))
    vp = w8k.shape[1]
    n_tiles = vp // HEAD_TILE_N  # 50 tiles of 4.0 MiB = 200 MiB (209.7 MB)
    ring_slots = min(10, max(2, n_dma + 2))

    def _kernel(x_ref, w_hbm, s_hbm, o_ref, w_ring, s_ring, w_sems, s_sems):
        x_val = x_ref[...]
        acc = jnp.zeros((m, HEAD_TILE_N), jnp.float32)

        def start_tile(t):
            slot = t % ring_slots
            c0 = t * HEAD_TILE_N
            pltpu.make_async_copy(
                w_hbm.at[:, pl.ds(c0, HEAD_TILE_N)],
                w_ring.at[slot],
                w_sems.at[slot],
            ).start()
            pltpu.make_async_copy(
                s_hbm.at[:, pl.ds(c0, HEAD_TILE_N)],
                s_ring.at[slot],
                s_sems.at[slot],
            ).start()

        def wait_tile(t):
            slot = t % ring_slots
            c0 = t * HEAD_TILE_N
            pltpu.make_async_copy(
                w_hbm.at[:, pl.ds(c0, HEAD_TILE_N)],
                w_ring.at[slot],
                w_sems.at[slot],
            ).wait()
            pltpu.make_async_copy(
                s_hbm.at[:, pl.ds(c0, HEAD_TILE_N)],
                s_ring.at[slot],
                s_sems.at[slot],
            ).wait()

        prefetch = min(n_dma, n_tiles)
        for t in range(prefetch):
            start_tile(t)

        for t in range(n_tiles):
            wait_tile(t)
            slot = t % ring_slots
            tile_out = (
                jnp.dot(x_val, w_ring[slot], preferred_element_type=jnp.float32)
                * s_ring[slot]
            )
            acc = acc + tile_out
            if t + prefetch < n_tiles:
                start_tile(t + prefetch)

        o_ref[...] = acc

    return pl.pallas_call(
        _kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=jax.ShapeDtypeStruct((m, HEAD_TILE_N), jnp.float32),
        scratch_shapes=[
            pltpu.VMEM((ring_slots, h, HEAD_TILE_N), FP8),
            pltpu.VMEM((ring_slots, 1, HEAD_TILE_N), jnp.float32),
            pltpu.SemaphoreType.DMA((ring_slots,)),
            pltpu.SemaphoreType.DMA((ring_slots,)),
        ],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=56 * 2**20),
        name=f"dflash_hbm_stream_dma{n_dma}",
    )(x.astype(jnp.bfloat16), w8k, scale)


def _coll_reduction_probe(
    x: jax.Array, *, use_gather_few: bool, rounds: int = COLL_PROBE_ROUNDS
) -> jax.Array:
    """Stage 0 arm 11/110: in-kernel Coll reduction probe over 11 rounds on [R, 8192].

    Uses muse_megakernel/common/coll.py directly (zero edits to common/).
    VMEM budget (R <= 64, H = 8192, Hl = 1024):
      gather_few (R <= 8): send [R, H//2] u32 (128 KiB) + pad [8, R, H//2] u32 (1 MiB).
      RS + AG (R <= 64): xpack [R, H//2] u32 (1 MiB) + o_rs [8, R, Hl//2] u32 (1 MiB)
        + o_send [R, Hl//2] u32 (128 KiB) + o_ag [8, R, Hl//2] u32 (1 MiB) -> 3.13 MiB.
    """
    from sglang_tpu.megakernels.muse_megakernel.common.coll import Coll
    from sglang_tpu.megakernels.muse_megakernel.common.packing import (
        _pack_bf16x2,
        _unpack_bf16x2,
    )

    rows_raw, h = x.shape
    rows = max(8, -(-rows_raw // 8) * 8)
    if rows > rows_raw:
        x = jnp.pad(x, ((0, rows - rows_raw), (0, 0)))
    hl = h // TP  # 1024

    if use_gather_few:

        def _kernel_few(x_ref, o_ref, send_ref, pad_ref, ssems, rsems):
            me = jax.lax.axis_index("model")
            barrier = pltpu.get_barrier_semaphore()
            for d in range(1, TP):
                pl.semaphore_signal(barrier, device_id=(jnp.mod(me + d, TP),))
            pl.semaphore_wait(barrier, TP - 1)
            coll = Coll(TP, me, "model", {"o1": pad_ref}, ssems, rsems, order="xor")
            cur = x_ref[...].astype(jnp.float32)
            for _ in range(rounds):
                send_ref[...] = _pack_bf16x2(cur)
                pad = coll.gather_few("o1", send_ref, me)
                tot = _unpack_bf16x2(pad[0])
                for d in range(1, TP):
                    tot = tot + _unpack_bf16x2(pad[d])
                cur = tot * jnp.float32(0.125)
            o_ref[...] = cur.astype(jnp.bfloat16)

        return pl.pallas_call(
            _kernel_few,
            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            out_shape=jax.ShapeDtypeStruct((rows, h), jnp.bfloat16),
            scratch_shapes=[
                pltpu.VMEM((rows, h // 2), jnp.uint32),
                pltpu.VMEM((TP, rows, h // 2), jnp.uint32),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
            ],
            compiler_params=pltpu.CompilerParams(
                collective_id=COLL_PROBE_ID, vmem_limit_bytes=32 * 2**20
            ),
            name=f"dflash_coll_probe_few_r{rows}",
        )(x.astype(jnp.bfloat16))

    def _kernel_rsag(
        x_ref, o_ref, xpack_ref, rs_pad, ag_send, ag_pad, ssems, rsems, pssems, prsems
    ):
        me = jax.lax.axis_index("model")
        barrier = pltpu.get_barrier_semaphore()
        for d in range(1, TP):
            pl.semaphore_signal(barrier, device_id=(jnp.mod(me + d, TP),))
        pl.semaphore_wait(barrier, TP - 1)
        coll = Coll(
            TP,
            me,
            "model",
            {"o_rs": rs_pad, "o_ag": ag_pad},
            ssems,
            rsems,
            order="xor",
            pair_ag=1,
            pair_ssems=pssems,
            pair_rsems=prsems,
        )
        cur = x_ref[...].astype(jnp.float32)
        for _ in range(rounds):
            send_col, finish_rs = coll.reduce_scatter_cols_streamed(
                "o_rs", xpack_ref, hl // 2
            )
            for m in range(TP):
                xpack_ref[:, m * (hl // 2) : (m + 1) * (hl // 2)] = _pack_bf16x2(
                    cur[:, m * hl : (m + 1) * hl]
                )
                send_col(m)
            pad_rs = finish_rs()
            mine = _unpack_bf16x2(pad_rs[0])
            for d in range(1, TP):
                mine = mine + _unpack_bf16x2(pad_rs[d])
            ag_send[...] = _pack_bf16x2(mine * jnp.float32(0.125))
            pad_ag = coll.all_gather_start("o_ag", ag_send, me)()
            cur = jnp.concatenate(
                [_unpack_bf16x2(pad_ag[d]) for d in range(TP)], axis=1
            )
        o_ref[...] = cur.astype(jnp.bfloat16)

    return pl.pallas_call(
        _kernel_rsag,
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=jax.ShapeDtypeStruct((rows, h), jnp.bfloat16),
        scratch_shapes=[
            pltpu.VMEM((rows, h // 2), jnp.uint32),
            pltpu.VMEM((TP, rows, hl // 2), jnp.uint32),
            pltpu.VMEM((rows, hl // 2), jnp.uint32),
            pltpu.VMEM((TP, rows, hl // 2), jnp.uint32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((7,)),
            pltpu.SemaphoreType.DMA((7,)),
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLL_PROBE_ID, vmem_limit_bytes=32 * 2**20
        ),
        name=f"dflash_coll_probe_rsag_r{rows}",
    )(x.astype(jnp.bfloat16))


def _kv_write_today(
    w: dict[str, Any],
    x: dict[str, Any],
    kv_bufs: list[jax.Array],
    *,
    block_size: int = BLOCK_SIZE,
):
    """Today's origin/main draft KV write in JAX (fc + AR + norm + 5x full QKV + fused rope write)."""
    from sglang_tpu.kernels.twoshot_all_reduce import twoshot_all_reduce
    from sglang_tpu.kv_fused_rope_write import fused_rope_write_kv_jax

    with jax.named_scope("dflash_kv_write"):
        fc_local = _fp8_matmul_jax_local(x["aux"], w["fc_w"], w["fc_s"]).astype(
            jnp.bfloat16
        )
        ctx = twoshot_all_reduce(fc_local, world_size=TP)
        ctx = _rmsnorm(ctx, w["hidden_norm_w"])
        ks, vs = [], []
        for l in range(N_LAYERS):
            # Today runs full qkv_proj [R, 8192] x [8192, 1280] and drops Q.
            qkv = _fp8_matmul_jax_local(ctx, w["qkv_w"][l], w["qkv_s"][l]).astype(
                jnp.bfloat16
            )
            k = qkv[:, Q_HEADS * HEAD_DIM : (Q_HEADS + KV_HEADS) * HEAD_DIM].reshape(
                -1, KV_HEADS, HEAD_DIM
            )
            v = qkv[:, (Q_HEADS + KV_HEADS) * HEAD_DIM :].reshape(
                -1, KV_HEADS, HEAD_DIM
            )
            k = _rmsnorm(k, w["k_norm_w"][l])
            ks.append(k)
            vs.append(v)
        k_all = jnp.stack(ks, axis=0)
        v_all = jnp.stack(vs, axis=0)
        new_kv = fused_rope_write_kv_jax(
            x["dst_starts"],
            x["src_starts"],
            x["span_lens"],
            k_all,
            v_all,
            x["cos"],
            x["sin"],
            *kv_bufs,
            max_span_len=block_size,
        )
    return list(new_kv)


def _draft_fwd_today(
    w: dict[str, Any],
    x: dict[str, Any],
    kv_bufs: list[jax.Array],
    b: int,
    *,
    block_size: int = BLOCK_SIZE,
):
    """Today's origin/main DFlash2 draft forward in JAX (embed AR + 5 layers + head + top-16 + sel)."""
    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
        ragged_paged_attention,
    )
    from sglang_tpu.kernels.twoshot_all_reduce import twoshot_all_reduce

    gamma = block_size - 1
    rows = b * block_size
    with jax.named_scope("dflash_draft_fwd"):
        # Embed all-reduce (1 of 11 two-shot ARs in today's draft program).
        h = twoshot_all_reduce(x["emb"], world_size=TP)
        residual = None
        new_kv: list[jax.Array] = []

        for l in range(N_LAYERS):
            if residual is None:
                residual = h
                h = _rmsnorm(h, w["in_norm_w"][l])
            else:
                residual = (
                    residual.astype(jnp.float32) + h.astype(jnp.float32)
                ).astype(jnp.bfloat16)
                h = _rmsnorm(residual, w["in_norm_w"][l])

            # Attention grouped conv prepare.
            c_attn = _fp8_matmul_jax_local(
                h, w["attn_conv_w"][l], w["attn_conv_s"][l]
            ).reshape(rows, 2, CONV_TAPS, CONV_GROUPS)
            h_conv = _grouped_conv_jax(
                h, c_attn[:, 0], w["attn_conv_base0"][l], block_size=block_size
            )

            # QKV + QK-norm + RoPE + RPA v3 non-causal SWA.
            qkv = _fp8_matmul_jax_local(h_conv, w["qkv_w"][l], w["qkv_s"][l]).astype(
                jnp.bfloat16
            )
            q = qkv[:, : Q_HEADS * HEAD_DIM].reshape(rows, Q_HEADS, HEAD_DIM)
            k = qkv[:, Q_HEADS * HEAD_DIM : (Q_HEADS + KV_HEADS) * HEAD_DIM].reshape(
                rows, KV_HEADS, HEAD_DIM
            )
            v = qkv[:, (Q_HEADS + KV_HEADS) * HEAD_DIM :].reshape(
                rows, KV_HEADS, HEAD_DIM
            )
            q = _apply_neox_rope(_rmsnorm(q, w["q_norm_w"][l]), x["cos"], x["sin"])
            k = _apply_neox_rope(_rmsnorm(k, w["k_norm_w"][l]), x["cos"], x["sin"])

            attn_out, kv_out = ragged_paged_attention(
                q,
                k.astype(FP8),
                v.astype(FP8),
                kv_bufs[l],
                x["kv_lens"],
                x["page_indices"],
                x["cu_q_lens"],
                x["cu_kv_lens"],
                x["distribution"],
                None,
                causal=0,
                sm_scale=SM_SCALE,
                sliding_window=SWA_WINDOW,
                decode_query_size=block_size,
            )
            new_kv.append(kv_out)

            # O proj + two-shot AR + attention conv finish + residual + post-attn norm.
            o_local = _fp8_matmul_jax_local(
                attn_out.reshape(rows, O_IN_LOCAL), w["o_w"][l], w["o_s"][l]
            ).astype(jnp.bfloat16)
            o_out = twoshot_all_reduce(o_local, world_size=TP)
            o_out = _grouped_conv_jax(
                o_out, c_attn[:, 1], w["attn_conv_base1"][l], block_size=block_size
            )
            residual = (
                residual.astype(jnp.float32) + o_out.astype(jnp.float32)
            ).astype(jnp.bfloat16)
            h = _rmsnorm(residual, w["post_norm_w"][l])

            # MLP grouped conv prepare + gate_up + SiLU + down + two-shot AR + conv finish.
            c_mlp = _fp8_matmul_jax_local(
                h, w["mlp_conv_w"][l], w["mlp_conv_s"][l]
            ).reshape(rows, 2, CONV_TAPS, CONV_GROUPS)
            h_mlp = _grouped_conv_jax(
                h, c_mlp[:, 0], w["mlp_conv_base0"][l], block_size=block_size
            )
            gu = _fp8_matmul_jax_local(h_mlp, w["gate_up_w"][l], w["gate_up_s"][l])
            act = (jax.nn.silu(gu[:, :INTER_LOCAL]) * gu[:, INTER_LOCAL:]).astype(
                jnp.bfloat16
            )
            d_local = _fp8_matmul_jax_local(act, w["down_w"][l], w["down_s"][l]).astype(
                jnp.bfloat16
            )
            d_out = twoshot_all_reduce(d_local, world_size=TP)
            h = _grouped_conv_jax(
                d_out, c_mlp[:, 1], w["mlp_conv_base1"][l], block_size=block_size
            )

        residual = (residual.astype(jnp.float32) + h.astype(jnp.float32)).astype(
            jnp.bfloat16
        )
        h_final = _rmsnorm(residual, w["final_norm_w"])

        # Draft rows: slots 1..block_size-1 of each block -> [gamma*b, 8192].
        draft_h = h_final.reshape(b, block_size, HIDDEN)[:, 1:, :].reshape(
            b * gamma, HIDDEN
        )

        # Target lm_head fp8 + local top-16 + all-gather + global top-16.
        logits = _fp8_head_jax_local(draft_h, w["head_w"], w["head_s"])
        col_idx = jnp.arange(V_PAD, dtype=jnp.int32)
        logits = jnp.where(col_idx[None, :] < V_LOCAL, logits, -jnp.inf)
        loc_vals, loc_idx = jax.lax.top_k(logits, TOP_K)
        me = jax.lax.axis_index("model")
        loc_ids = loc_idx.astype(jnp.int32) + me * jnp.int32(V_LOCAL)

        all_vals = jax.lax.all_gather(loc_vals, "model", axis=1, tiled=True)
        all_ids = jax.lax.all_gather(loc_ids, "model", axis=1, tiled=True)
        cand_vals, pick = jax.lax.top_k(all_vals, TOP_K)
        cand_vals = _transform_unary_logits(cand_vals)
        cand_ids = jnp.take_along_axis(all_ids, pick, axis=1)

        # Selector hidden_projection (bf16 [3*b, 8192] @ [8192, 256]).
        sel_h = jnp.dot(
            draft_h.astype(jnp.bfloat16),
            w["sel_proj"].astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    return (cand_ids, cand_vals, draft_h, sel_h), new_kv


def _draft_head_f32_ref(
    draft_h: jax.Array, head_w: jax.Array, head_s: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Plain f32 JAX reference for head + global top-16 (lowest-id deterministic tie-break)."""
    logits = jnp.dot(
        draft_h.astype(jnp.float32), head_w.astype(jnp.float32)
    ) * head_s.astype(jnp.float32)
    col_idx = jnp.arange(V_PAD, dtype=jnp.int32)
    logits = jnp.where(col_idx[None, :] < V_LOCAL, logits, -jnp.inf)
    loc_vals, loc_idx = jax.lax.top_k(logits, TOP_K)
    me = jax.lax.axis_index("model")
    loc_ids = loc_idx.astype(jnp.int32) + me * jnp.int32(V_LOCAL)
    all_vals = jax.lax.all_gather(loc_vals, "model", axis=1, tiled=True)
    all_ids = jax.lax.all_gather(loc_ids, "model", axis=1, tiled=True)
    cand_vals, pick = jax.lax.top_k(all_vals, TOP_K)
    cand_vals = _transform_unary_logits(cand_vals)
    cand_ids = jnp.take_along_axis(all_ids, pick, axis=1)
    return cand_ids, cand_vals


def _metrics_dict(
    cand_ids: jax.Array,
    cand_vals: jax.Array,
    ref_ids: jax.Array,
    ref_vals: jax.Array,
    ab_ids: jax.Array,
    ab_vals: jax.Array,
    h_rel: jax.Array | None = None,
) -> dict[str, jax.Array]:
    """Return 1.0 + metric dict so Anvil ref_err against 1.0 reports each metric directly."""
    ref_diff = cand_vals.astype(jnp.float32) - ref_vals.astype(jnp.float32)
    ref_rel = jnp.linalg.norm(ref_diff) / (
        jnp.linalg.norm(ref_vals.astype(jnp.float32)) + 1e-12
    )
    ref_max = jnp.max(jnp.abs(ref_diff))
    ab_diff = cand_vals.astype(jnp.float32) - ab_vals.astype(jnp.float32)
    ab_rel = jnp.linalg.norm(ab_diff) / (
        jnp.linalg.norm(ab_vals.astype(jnp.float32)) + 1e-12
    )
    ab_max = jnp.max(jnp.abs(ab_diff))
    id_mismatches = jnp.sum(cand_ids != ab_ids).astype(jnp.float32)
    gathered_ids = jax.lax.all_gather(cand_ids, "model", axis=0)
    max_rank_diff = jnp.max(jnp.abs(gathered_ids - gathered_ids[0:1])).astype(
        jnp.float32
    )
    one = jnp.ones((1,), jnp.float32)
    out = {
        "ref_rel": one + ref_rel,
        "ref_max": one + ref_max,
        "ab_rel": one + ab_rel,
        "ab_max": one + ab_max,
        "id_mismatches": one + id_mismatches,
        "max_rank_id_diff": one + max_rank_diff,
    }
    if h_rel is not None:
        out["h_rel"] = one + h_rel
    return out


_REPLICATED_WEIGHTS = frozenset(
    {
        "attn_conv_w",
        "attn_conv_s",
        "attn_conv_base0",
        "attn_conv_base1",
        "mlp_conv_w",
        "mlp_conv_s",
        "mlp_conv_base0",
        "mlp_conv_base1",
        "in_norm_w",
        "post_norm_w",
        "q_norm_w",
        "k_norm_w",
        "final_norm_w",
        "hidden_norm_w",
        "sel_proj",
    }
)


class DFlashDraftMK(JaxBenchCase):
    """Anvil v2 JaxBenchCase for Muse Spark DFlash2 Pallas fusion (TP8, 2x2x1)."""

    MODEL: ClassVar[object] = "muse-spark-dflash2-pallas-tp8-v2"
    BUCKET: ClassVar[type[DraftBucket]] = DraftBucket
    DONATE_INPUTS: ClassVar[bool] = True
    GRID: ClassVar[dict[str, list[Any]]] = {
        "arm": [0, 12, 13, 101, 102, 104, 11, 110],
        "b": [1, 2, 4, 8, 12, 16],
        "block_size": [4],
        "numerics": [0],
        "swa": [2048],
        "llo": ["all"],
    }

    def mesh(self, devices: Sequence[jax.Device]) -> jax.sharding.Mesh:
        return jax.sharding.Mesh(
            np.asarray(sorted(devices, key=lambda d: d.id)[:TP]), ("model",)
        )

    def bucket(self, shape: DraftBucket) -> DraftBucket:
        if shape.arm in (10, 101, 102, 104, 106) and shape.b not in (1, 4, 12):
            raise Unsupported(
                f"HBM stream probe only needs b in (1, 4, 12), got b={shape.b}"
            )
        if shape.arm == 2 and shape.rows > 32:
            raise Unsupported(
                f"arm=2 (K2 untiled) supports R <= 32, got rows={shape.rows}"
            )
        if shape.arm in (1, 2, 3, 4, 5):
            # Verify pluggable kernel module exists at plan time so missing stages fail loudly.
            self._resolve_pluggable(shape.arm)
        return DraftBucket(
            arm=shape.arm,
            b=shape.b,
            block_size=shape.block_size,
            numerics=shape.numerics,
            swa=0,
        )

    @staticmethod
    def _resolve_pluggable(arm: int) -> Any:
        try:
            if arm == 1:
                from sglang_tpu.kernels.fp8_head_topk import fp8_head_topk

                return fp8_head_topk
            if arm in (2, 3):
                from sglang_tpu.megakernels.dflash_megakernel.ops import (
                    dflash_draft_block,
                )

                return dflash_draft_block
            if arm == 4:
                from sglang_tpu.megakernels.dflash_megakernel.kv_writer import (
                    dflash_kv_writer,
                )

                return dflash_kv_writer
            if arm == 5:
                from sglang_tpu.megakernels.dflash_megakernel.kv_writer import (
                    dflash_kv_writer,
                )
                from sglang_tpu.megakernels.dflash_megakernel.ops import (
                    dflash_draft_block,
                )

                return (dflash_kv_writer, dflash_draft_block)
        except ImportError as exc:
            raise Unsupported(
                f"arm={arm} kernel not yet landed in checkout: {exc}"
            ) from exc
        return None

    def weight_specs(self, mesh: jax.sharding.Mesh) -> dict[str, Any]:
        # Each layer weight is its own leaf buffer (matching serving's per-layer
        # TpuFp8LinearMethod tensors) so XLA never emits HBM slice_bitcast copies.
        conv_base_shape = (CONV_TAPS, CONV_GROUPS, CONV_GROUP_SIZE)
        return {
            "qkv_w": [_spec(mesh, (HIDDEN, QKV_LOCAL), FP8) for _ in range(N_LAYERS)],
            "qkv_s": [
                _spec(mesh, (1, QKV_LOCAL), jnp.float32) for _ in range(N_LAYERS)
            ],
            "o_w": [_spec(mesh, (O_IN_LOCAL, HIDDEN), FP8) for _ in range(N_LAYERS)],
            "o_s": [_spec(mesh, (1, HIDDEN), jnp.float32) for _ in range(N_LAYERS)],
            "attn_conv_w": [
                _spec(mesh, (HIDDEN, CONV_PROJ_OUT), FP8) for _ in range(N_LAYERS)
            ],
            "attn_conv_s": [
                _spec(mesh, (1, CONV_PROJ_OUT), jnp.float32) for _ in range(N_LAYERS)
            ],
            "attn_conv_base0": [
                _spec(mesh, conv_base_shape, jnp.bfloat16) for _ in range(N_LAYERS)
            ],
            "attn_conv_base1": [
                _spec(mesh, conv_base_shape, jnp.bfloat16) for _ in range(N_LAYERS)
            ],
            "mlp_conv_w": [
                _spec(mesh, (HIDDEN, CONV_PROJ_OUT), FP8) for _ in range(N_LAYERS)
            ],
            "mlp_conv_s": [
                _spec(mesh, (1, CONV_PROJ_OUT), jnp.float32) for _ in range(N_LAYERS)
            ],
            "mlp_conv_base0": [
                _spec(mesh, conv_base_shape, jnp.bfloat16) for _ in range(N_LAYERS)
            ],
            "mlp_conv_base1": [
                _spec(mesh, conv_base_shape, jnp.bfloat16) for _ in range(N_LAYERS)
            ],
            "gate_up_w": [
                _spec(mesh, (HIDDEN, GATE_UP_LOCAL), FP8) for _ in range(N_LAYERS)
            ],
            "gate_up_s": [
                _spec(mesh, (1, GATE_UP_LOCAL), jnp.float32) for _ in range(N_LAYERS)
            ],
            "down_w": [
                _spec(mesh, (INTER_LOCAL, HIDDEN), FP8) for _ in range(N_LAYERS)
            ],
            "down_s": [_spec(mesh, (1, HIDDEN), jnp.float32) for _ in range(N_LAYERS)],
            "fc_w": _spec(mesh, (FC_IN_LOCAL, HIDDEN), FP8),
            "fc_s": _spec(mesh, (1, HIDDEN), jnp.float32),
            "head_w": _spec(mesh, (HIDDEN, V_PAD), FP8),
            "head_s": _spec(mesh, (1, V_PAD), jnp.float32),
            "sel_proj": _spec(mesh, (HIDDEN, SELECTOR_RANK), jnp.bfloat16),
            "in_norm_w": [
                _spec(mesh, (HIDDEN,), jnp.bfloat16) for _ in range(N_LAYERS)
            ],
            "post_norm_w": [
                _spec(mesh, (HIDDEN,), jnp.bfloat16) for _ in range(N_LAYERS)
            ],
            "q_norm_w": [
                _spec(mesh, (HEAD_DIM,), jnp.bfloat16) for _ in range(N_LAYERS)
            ],
            "k_norm_w": [
                _spec(mesh, (HEAD_DIM,), jnp.bfloat16) for _ in range(N_LAYERS)
            ],
            "final_norm_w": _spec(mesh, (HIDDEN,), jnp.bfloat16),
            "hidden_norm_w": _spec(mesh, (HIDDEN,), jnp.bfloat16),
            **self._packed_smalls_specs(mesh),
        }

    @staticmethod
    def _packed_smalls_specs(
        mesh: jax.sharding.Mesh,
    ) -> dict[str, jax.ShapeDtypeStruct]:
        try:
            from sglang_tpu.megakernels.dflash_megakernel.config import (
                DFLASH_SMALL_ROWS,
            )
        except ImportError:
            return {}
        return {
            "dflash_smalls": _spec(
                mesh, (N_LAYERS, DFLASH_SMALL_ROWS, HIDDEN), jnp.float32
            ),
            "dflash_final_norm": _spec(mesh, (8, HIDDEN), jnp.float32),
        }

    def load_weights(self, mesh: jax.sharding.Mesh) -> dict[str, Any]:
        specs = self.weight_specs(mesh)
        base_specs = {
            k: v
            for k, v in specs.items()
            if k not in ("dflash_smalls", "dflash_final_norm")
        }

        def _make_leaf(
            name: str, spec: jax.ShapeDtypeStruct, salt_base: int
        ) -> jax.Array:
            replicated = name in _REPLICATED_WEIGHTS
            gen_shape = (
                (spec.shape[0] // TP, *spec.shape[1:]) if replicated else spec.shape
            )
            if spec.dtype == FP8:
                arr = _fp8_weight(gen_shape, salt=10 + salt_base)
            elif name == "head_s":
                arr = _fp8_scale(gen_shape, salt=100 + salt_base, live_cols=V_LOCAL)
            elif name.endswith("_s"):
                arr = _fp8_scale(gen_shape, salt=100 + salt_base)
            elif "norm_w" in name:
                arr = (1.0 + _normal(gen_shape, salt=200 + salt_base, std=0.05)).astype(
                    jnp.bfloat16
                )
            elif "conv_base" in name:
                arr = (0.5 + _normal(gen_shape, salt=250 + salt_base, std=0.05)).astype(
                    jnp.bfloat16
                )
            else:
                arr = _normal(gen_shape, salt=300 + salt_base, std=0.02).astype(
                    spec.dtype
                )
            return jnp.concatenate([arr] * TP, axis=0) if replicated else arr

        def build() -> dict[str, Any]:
            out: dict[str, Any] = {}
            salt = 0
            for name, spec_or_list in base_specs.items():
                if isinstance(spec_or_list, list):
                    out[name] = []
                    for l_spec in spec_or_list:
                        out[name].append(_make_leaf(name, l_spec, salt))
                        salt += 1
                else:
                    out[name] = _make_leaf(name, spec_or_list, salt)
                    salt += 1
            return out

        weights = jax.jit(
            build, out_shardings=jax.tree.map(lambda s: s.sharding, base_specs)
        )()
        if "dflash_smalls" in specs:
            from sglang_tpu.megakernels.dflash_megakernel.config import DFlashMKConfig
            from sglang_tpu.megakernels.dflash_megakernel.weights import (
                pack_dflash_smalls,
            )

            cfg = DFlashMKConfig.for_muse_spark(b=1, tp=TP)
            w_spec = jax.tree.map(lambda _: P("model"), base_specs)
            with mesh:
                smalls, final_norm = jax.jit(
                    jax.shard_map(
                        lambda w_loc: pack_dflash_smalls(w_loc, cfg=cfg),
                        in_specs=(w_spec,),
                        out_specs=(P("model"), P("model")),
                        check_vma=False,
                    )
                )(weights)
            weights["dflash_smalls"] = smalls
            weights["dflash_final_norm"] = final_norm
        return weights

    def input_specs(
        self, mesh: jax.sharding.Mesh, bucket: DraftBucket
    ) -> dict[str, Any]:
        rows = bucket.rows
        b = bucket.b
        kv_shape = (NUM_KV_PAGES, PAGE_SIZE, KV_HEADS_PACKED, KV_PACKING, HEAD_DIM)
        return {
            "emb": _spec(mesh, (rows, HIDDEN), jnp.bfloat16),
            "aux": _spec(mesh, (rows, FC_IN_LOCAL), jnp.bfloat16),
            "cos": _spec(mesh, (rows, 1, HEAD_DIM // 2), jnp.bfloat16),
            "sin": _spec(mesh, (rows, 1, HEAD_DIM // 2), jnp.bfloat16),
            "kv_lens": _spec(mesh, (b,), jnp.int32),
            "page_indices": _spec(mesh, (b * MAX_PAGES_PER_REQ,), jnp.int32),
            "cu_q_lens": _spec(mesh, (b + 1,), jnp.int32),
            "cu_kv_lens": _spec(mesh, (b + 1,), jnp.int32),
            "distribution": _spec(mesh, (3,), jnp.int32),
            "dst_starts": _spec(mesh, (b,), jnp.int32),
            "src_starts": _spec(mesh, (b,), jnp.int32),
            "span_lens": _spec(mesh, (b,), jnp.int32),
            "kv": [_spec(mesh, kv_shape, FP8) for _ in range(N_LAYERS)],
        }

    def init_inputs(
        self,
        mesh: jax.sharding.Mesh,
        bucket: DraftBucket,
        run_params: Mapping[str, jax.Array],
    ) -> dict[str, Any]:
        swa = jnp.asarray(run_params["swa"], dtype=jnp.int32)
        b = bucket.b
        bs = bucket.block_size
        rows = bucket.rows
        specs = self.input_specs(mesh, bucket)

        # Per-rank identical metadata stacked TP times along axis 0.
        kv_lens_1 = jnp.full((b,), swa + bs, dtype=jnp.int32)
        pages_1 = jnp.arange(b * MAX_PAGES_PER_REQ, dtype=jnp.int32)
        cu_q_1 = jnp.arange(b + 1, dtype=jnp.int32) * jnp.int32(bs)
        cu_kv_1 = jnp.arange(b + 1, dtype=jnp.int32) * jnp.int32(
            MAX_PAGES_PER_REQ * PAGE_SIZE
        )
        dist_1 = jnp.array([b, b, b], dtype=jnp.int32)
        # Write spans land in the tail slots of each request's SWA window (distinct pages).
        dst_starts_1 = jnp.arange(b, dtype=jnp.int32) * jnp.int32(
            MAX_PAGES_PER_REQ * PAGE_SIZE
        ) + jnp.minimum(swa, jnp.int32(SWA_WINDOW - bs))
        src_starts_1 = jnp.arange(b, dtype=jnp.int32) * jnp.int32(bs)
        span_lens_1 = jnp.full((b,), bs, dtype=jnp.int32)

        def tile_tp(arr: jax.Array) -> jax.Array:
            return jnp.concatenate([arr] * TP, axis=0)

        angles = jnp.arange(rows, dtype=jnp.float32)[:, None, None] * jnp.exp(
            -jnp.arange(HEAD_DIM // 2, dtype=jnp.float32)[None, None, :]
            * (math.log(10000.0) / (HEAD_DIM // 2))
        )
        cos_1 = jnp.cos(angles).astype(jnp.bfloat16)
        sin_1 = jnp.sin(angles).astype(jnp.bfloat16)

        return {
            "emb": _normal(specs["emb"].shape, salt=501, std=0.25).astype(jnp.bfloat16),
            "aux": _normal(specs["aux"].shape, salt=502, std=0.25).astype(jnp.bfloat16),
            "cos": tile_tp(cos_1),
            "sin": tile_tp(sin_1),
            "kv_lens": tile_tp(kv_lens_1),
            "page_indices": tile_tp(pages_1),
            "cu_q_lens": tile_tp(cu_q_1),
            "cu_kv_lens": tile_tp(cu_kv_1),
            "distribution": tile_tp(dist_1),
            "dst_starts": tile_tp(dst_starts_1),
            "src_starts": tile_tp(src_starts_1),
            "span_lens": tile_tp(span_lens_1),
            "kv": [
                jnp.clip(
                    _normal(specs["kv"][l].shape, salt=600 + l, std=0.5), -4.0, 4.0
                ).astype(FP8)
                for l in range(N_LAYERS)
            ],
        }

    def forward(
        self, weights: dict[str, Any], inputs: dict[str, Any], bucket: DraftBucket
    ) -> tuple[Any, dict[str, Any]]:
        arm = bucket.arm
        b = bucket.b
        bs = bucket.block_size
        gamma = bucket.gamma
        rows = bucket.rows
        numerics = bucket.numerics

        def body(w: dict[str, Any], x: dict[str, Any]) -> tuple[Any, list[jax.Array]]:
            kv = x["kv"]

            if arm in (10, 101, 102, 104, 106):
                n_dma = 4 if arm in (10, 104) else (arm - 100)
                draft_h = x["emb"][: b * gamma]
                out = _hbm_stream_probe(draft_h, w["head_w"], w["head_s"], n_dma=n_dma)
                return out, kv

            if arm in (11, 110):
                use_few = arm == 11 and rows <= 8
                out = _coll_reduction_probe(x["emb"], use_gather_few=use_few)
                return out, kv

            if arm == 13:
                new_kv = _kv_write_today(w, x, kv, block_size=bs)
                return new_kv[-1][0, 0, 0, 0, :8], new_kv

            if arm == 12:
                outs, new_kv = _draft_fwd_today(w, x, kv, b, block_size=bs)
                if numerics:
                    cand_ids, cand_vals, draft_h, _ = outs
                    ref_ids, ref_vals = _draft_head_f32_ref(
                        draft_h, w["head_w"], w["head_s"]
                    )
                    return (
                        _metrics_dict(
                            cand_ids, cand_vals, ref_ids, ref_vals, cand_ids, cand_vals
                        ),
                        new_kv,
                    )
                return outs, new_kv

            if arm == 0:
                kv1 = _kv_write_today(w, x, kv, block_size=bs)
                outs, kv2 = _draft_fwd_today(w, x, kv1, b, block_size=bs)
                if numerics:
                    cand_ids, cand_vals, draft_h, _ = outs
                    ref_ids, ref_vals = _draft_head_f32_ref(
                        draft_h, w["head_w"], w["head_s"]
                    )
                    return (
                        _metrics_dict(
                            cand_ids, cand_vals, ref_ids, ref_vals, cand_ids, cand_vals
                        ),
                        kv2,
                    )
                return outs, kv2

            if arm == 1:
                fp8_head_topk = self._resolve_pluggable(1)
                draft_h = x["emb"][: b * gamma]
                cand_ids, cand_vals = fp8_head_topk(
                    draft_h,
                    w["head_w"],
                    w["head_s"],
                    k=TOP_K,
                    vocab_size=VOCAB_SIZE,
                    shard_vocab_size=V_LOCAL,
                    tp=TP,
                    axis_name="model",
                    output_multiplier=OUTPUT_MULTIPLIER,
                    final_logit_softcapping=FINAL_LOGIT_SOFTCAPPING,
                )
                if numerics:
                    logits_ab = _fp8_head_jax_local(draft_h, w["head_w"], w["head_s"])
                    col_idx = jnp.arange(V_PAD, dtype=jnp.int32)
                    logits_ab = jnp.where(
                        col_idx[None, :] < V_LOCAL, logits_ab, -jnp.inf
                    )
                    lv, li = jax.lax.top_k(logits_ab, TOP_K)
                    me = jax.lax.axis_index("model")
                    av = jax.lax.all_gather(lv, "model", axis=1, tiled=True)
                    ai = jax.lax.all_gather(
                        li.astype(jnp.int32) + me * jnp.int32(V_LOCAL),
                        "model",
                        axis=1,
                        tiled=True,
                    )
                    ab_vals, pick = jax.lax.top_k(av, TOP_K)
                    ab_vals = _transform_unary_logits(ab_vals)
                    ab_ids = jnp.take_along_axis(ai, pick, axis=1)
                    ref_ids, ref_vals = _draft_head_f32_ref(
                        draft_h, w["head_w"], w["head_s"]
                    )
                    return (
                        _metrics_dict(
                            cand_ids, cand_vals, ref_ids, ref_vals, ab_ids, ab_vals
                        ),
                        kv,
                    )
                return (cand_ids, cand_vals), kv

            if arm == 4:
                dflash_kv_writer = self._resolve_pluggable(4)
                kv_copy = [jnp.array(k) for k in kv] if numerics else kv
                new_kv = list(dflash_kv_writer(w, x, kv, max_span_len=bs))
                if numerics:
                    ab_kv = _kv_write_today(w, x, kv_copy, block_size=bs)
                    diffs = [
                        (a.astype(jnp.float32) - c.astype(jnp.float32))
                        for a, c in zip(new_kv, ab_kv)
                    ]
                    max_abs = jnp.max(jnp.stack([jnp.max(jnp.abs(d)) for d in diffs]))
                    num = jnp.sqrt(jnp.sum(jnp.stack([jnp.sum(d * d) for d in diffs])))
                    den = jnp.sqrt(
                        jnp.sum(
                            jnp.stack(
                                [jnp.sum(c.astype(jnp.float32) ** 2) for c in ab_kv]
                            )
                        )
                    )
                    rel_l2 = num / (den + 1e-12)
                    # Verify untouched prefix slots (page 0 slot 0) have 0 exact-bit drift.
                    untouched_drift = jnp.max(
                        jnp.stack(
                            [
                                jnp.sum(
                                    a[0, 0].view(jnp.uint8) != c[0, 0].view(jnp.uint8)
                                ).astype(jnp.float32)
                                for a, c in zip(new_kv, ab_kv)
                            ]
                        )
                    )
                    one = jnp.ones((1,), jnp.float32)
                    return {
                        "kv_rel_l2": one + rel_l2,
                        "kv_max_abs": one + max_abs,
                        "untouched_drift": one + untouched_drift,
                    }, new_kv
                return new_kv[-1][0, 0, 0, 0, :8], new_kv

            if arm in (2, 3):
                dflash_draft_block = self._resolve_pluggable(arm)
                kv_copy = [jnp.array(k) for k in kv] if numerics else kv
                outs, new_kv = dflash_draft_block(
                    w, x, kv, b=b, block_size=bs, conv_slice=False
                )
                if numerics:
                    cand_ids, cand_vals, draft_h = outs[:3]
                    ab_outs, _ = _draft_fwd_today(w, x, kv_copy, b, block_size=bs)
                    ab_ids, ab_vals, ab_h, _ = ab_outs
                    ref_ids, ref_vals = _draft_head_f32_ref(
                        ab_h, w["head_w"], w["head_s"]
                    )
                    h_diff = draft_h.astype(jnp.float32) - ab_h.astype(jnp.float32)
                    h_rel = jnp.linalg.norm(h_diff) / (
                        jnp.linalg.norm(ab_h.astype(jnp.float32)) + 1e-12
                    )
                    return (
                        _metrics_dict(
                            cand_ids,
                            cand_vals,
                            ref_ids,
                            ref_vals,
                            ab_ids,
                            ab_vals,
                            h_rel=h_rel,
                        ),
                        list(new_kv),
                    )
                return outs, list(new_kv)

            if arm == 5:
                dflash_kv_writer, dflash_draft_block = self._resolve_pluggable(5)
                kv_copy = [jnp.array(k) for k in kv] if numerics else kv
                kv1 = list(dflash_kv_writer(w, x, kv, max_span_len=bs))
                outs, kv2 = dflash_draft_block(
                    w, x, kv1, b=b, block_size=bs, conv_slice=False
                )
                if numerics:
                    cand_ids, cand_vals, draft_h = outs[:3]
                    ab_kv1 = _kv_write_today(w, x, kv_copy, block_size=bs)
                    ab_outs, _ = _draft_fwd_today(w, x, ab_kv1, b, block_size=bs)
                    ab_ids, ab_vals, ab_h, _ = ab_outs
                    ref_ids, ref_vals = _draft_head_f32_ref(
                        ab_h, w["head_w"], w["head_s"]
                    )
                    h_diff = draft_h.astype(jnp.float32) - ab_h.astype(jnp.float32)
                    h_rel = jnp.linalg.norm(h_diff) / (
                        jnp.linalg.norm(ab_h.astype(jnp.float32)) + 1e-12
                    )
                    return (
                        _metrics_dict(
                            cand_ids,
                            cand_vals,
                            ref_ids,
                            ref_vals,
                            ab_ids,
                            ab_vals,
                            h_rel=h_rel,
                        ),
                        list(kv2),
                    )
                return outs, list(kv2)

            raise ValueError(f"Unhandled arm={arm}")

        w_spec = jax.tree.map(lambda _: P("model"), weights)
        x_spec = jax.tree.map(lambda _: P("model"), inputs)
        if numerics:
            if arm == 4:
                keys = ("kv_rel_l2", "kv_max_abs", "untouched_drift")
            elif arm in (2, 3, 5):
                keys = (
                    "ref_rel",
                    "ref_max",
                    "ab_rel",
                    "ab_max",
                    "id_mismatches",
                    "max_rank_id_diff",
                    "h_rel",
                )
            else:
                keys = (
                    "ref_rel",
                    "ref_max",
                    "ab_rel",
                    "ab_max",
                    "id_mismatches",
                    "max_rank_id_diff",
                )
            out_leaf_spec: Any = {k: P("model") for k in keys}
        elif arm in (10, 101, 102, 104, 106, 11, 110, 13, 4):
            out_leaf_spec = P("model")
        elif arm == 1:
            out_leaf_spec = (P("model"), P("model"))
        elif arm in (0, 12):
            out_leaf_spec = (P("model"), P("model"), P("model"), P("model"))
        else:
            out_leaf_spec = (P("model"), P("model"), P("model"))
        out_spec = (out_leaf_spec, [P("model")] * N_LAYERS)
        out, new_kv = jax.shard_map(
            body,
            in_specs=(w_spec, x_spec),
            out_specs=out_spec,
            check_vma=False,
        )(weights, inputs)
        return out, {**inputs, "kv": new_kv}

    def programs(self, mesh: jax.sharding.Mesh, bucket: DraftBucket) -> dict[str, Any]:
        progs = super().programs(mesh, bucket)
        if not bucket.numerics:
            progs.pop("reference", None)
        return progs

    def reference_forward(
        self, weights: dict[str, Any], inputs: dict[str, Any], bucket: DraftBucket
    ) -> dict[str, jax.Array]:
        """Reference 1.0 vector per metric key when numerics=1 so ref_err == metric."""
        del weights, inputs
        if bucket.arm == 4:
            keys = ("kv_rel_l2", "kv_max_abs", "untouched_drift")
        elif bucket.arm in (2, 3, 5):
            keys = (
                "ref_rel",
                "ref_max",
                "ab_rel",
                "ab_max",
                "id_mismatches",
                "max_rank_id_diff",
                "h_rel",
            )
        else:
            keys = (
                "ref_rel",
                "ref_max",
                "ab_rel",
                "ab_max",
                "id_mismatches",
                "max_rank_id_diff",
            )
        return {k: jnp.ones((TP,), jnp.float32) for k in keys}

    def describe(self, b: DraftBucket) -> str:
        labels = {
            0: "today(kv+draft)",
            12: "today(draft)",
            13: "today(kv_write)",
            1: "K3(fp8_head_topk)",
            2: "K2(untiled)",
            3: "K2(tiled)",
            4: "K1(kv_writer)",
            5: "K1+K2(full)",
            10: "probe(hbm_4dma,209.7MB)",
            101: "probe(hbm_1dma,209.7MB)",
            102: "probe(hbm_2dma,209.7MB)",
            104: "probe(hbm_4dma,209.7MB)",
            11: f"probe(coll_11x,{'few' if b.rows <= 8 else 'rsag'})",
            110: "probe(coll_11x,rsag)",
        }
        return f"{labels.get(b.arm, f'arm{b.arm}')} b={b.b} bs={b.block_size} R={b.rows} swa={b.swa} num={b.numerics}"
