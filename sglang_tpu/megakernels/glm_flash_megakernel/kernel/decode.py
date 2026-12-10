"""GLM-5.3-Flash megakernel: one Pallas program per device per target step.

A step is `n_req` requests of `n_query` rows each (row r = b * Q + qi). The kernel owns
nothing between steps: it reads serving's paged nope / raw / pooled-record pools and
the committed KDA state rows through the step's page table and row ids, and emits the
step's new rows and KDA checkpoints as outputs for `writeback.row_write_call`, because
XLA copies every operand that a kernel with remote DMA aliases.
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.glm_flash_megakernel.layout import (
    pool_block_row,
    pool_owner,
)

from . import phases as K
from . import pools as PL

F32 = jnp.float32
BF16 = jnp.bfloat16
AXIS = "tp"


# Names in-kernel regions for a device trace (libtpu --xla_enable_custom_call_region_trace=true).
# Dev knob: GLM_FLASH_MK_TRACE=1 at boot; the scopes cost nothing otherwise.
_TRACE = os.environ.get("GLM_FLASH_MK_TRACE") == "1"


def _scope(name):
    return jax.named_scope(name) if _TRACE else contextlib.nullcontext()


def _wait(copy, name):
    with _scope(name):
        copy.wait()


def kda_ord(L):
    return L - (L + 1) // 4


def dsa_ord(L):
    return (L - 3) // 4


def moe_ord(L):
    return L - 3


# meta is [live requests, 7 reserved words, then one raw-ring base page per request].
META_RAW_BASE = 8


@dataclasses.dataclass(frozen=True)
class KernelConfig:
    max_len: int
    n_periods: int = 10
    tile_rows: int = 256
    vmem_mib: int = 110
    # Expert ring slots: slots - 1 experts stream while one computes.
    slots: int = 4
    ring: bool = True
    n_query: int = 1
    n_req: int = 1
    page_size: int = 128
    # Stride of serving's page table (None: max_len / page_size).
    table_pages: int | None = None
    n_layers: int | None = None
    attn_tile: int = 512
    # Pooled-record tiles in flight during the indexer scan (rec_slots - 1 prefetched).
    rec_slots: int = 2
    # Selected pools fetched per attention group; attention reads only selected pools.
    gather_slots: int = 128
    # Context parallel DSA: each chip scans, selects and attends the tiles whose index is
    # its rank modulo tp; the top-k threshold and the attention partials merge across chips.
    context_parallel: bool = False
    fp8_kda: bool = True
    # Static layer indices: the period loop body spills ~36 MiB of VMEM at 32 rows.
    unroll_periods: bool = False
    # One bf16 slab buffer (saves slab_rows x H x 2 B); the next layer's slab streams in
    # during this layer's MLP instead of its whole body.
    single_slab: bool = False
    ch_experts: bool = True
    # K-major dense ring slots: km_slots - 1 tiles stream while one computes.
    km_slots: int = 4
    embed_2d: bool = False
    init_streams: bool = False
    # Pages per request slot of the pooled indexer's raw ring (kv_pool.kpool_raw_ring_pages);
    # 0: raw rows share the page table. With a ring, meta[META_RAW_BASE + b] is request
    # b's first ring page.
    raw_ring_pages_cnt: int = 0
    # Ranks the sparse-MLA latent cache is split across (SGLANG_TPU_DSA_MLA_KV_SHARDS): rank r
    # holds token offsets [r * P/C, (r + 1) * P/C) of every page. 1: whole; else tp (CP).
    mla_shards: int = 1
    # Ranks the pooled index-key cache is split across (SGLANG_TPU_DSA_INDEX_KV_SHARD): rank r
    # holds the records of the pools at its latent offsets of every page. 1: whole; else tp.
    index_shards: int = 1
    # Split index keys, 2+ requests: every request's local top-k and the global cut at once
    # (one score exchange per layer) while each holds at most this many local score rows.
    cp_batch_rows: int = 0
    # K-major weight tile width; the packed weights are shared by every bucket, so
    # a server sets it once (None: 512 for a one-row kernel, else 256).
    km_tile: int | None = None
    # Head-parallel DSA across the step's requests: raw rows and record tiles prefetched
    # at layer start, absorb / output projections over all rows, live requests only.
    dsa_batch: bool = False
    # dsa_batch: a request with at most this many cached tokens attends every page under
    # its pool mask (no compaction, page DMAs); longer ones gather selected blocks.
    dense_tokens: int = 16384

    @property
    def split_router(self) -> bool:
        """Router weights in two halves through a half-size buffer above 16 rows (VMEM)."""
        return self.rows > 16

    @property
    def km_cols(self) -> int:
        if self.km_tile is not None:
            return self.km_tile
        return 512 if self.rows == 1 else 256

    @property
    def rows(self) -> int:
        return self.n_req * self.n_query

    @property
    def pages_per_seq(self) -> int:
        if self.table_pages is not None:
            return self.table_pages
        return self.max_len // self.page_size

    def __post_init__(self):
        if self.max_len % self.attn_tile:
            raise ValueError(
                f"max_len={self.max_len} must be a multiple of "
                f"attn_tile={self.attn_tile}"
            )
        if self.attn_tile % self.page_size:
            raise ValueError(
                f"attn_tile={self.attn_tile} must be a multiple of "
                f"page_size={self.page_size}"
            )

    def layers(self, spec) -> int:
        """How many decoder layers this configuration actually runs."""
        n = min(
            spec.num_hidden_layers, spec.first_k_dense_replace + 4 * self.n_periods + 2
        )
        return n if self.n_layers is None else min(n, self.n_layers)


class SlabIndex:
    """Slab offsets keyed by layer kind, since the rolled loop's layer index is traced."""

    def __init__(self, small_map, small_f32_map, spec):
        self.m = {k: (v[0], v[1], tuple(v[2])) for k, v in small_map.items()}
        by_kind: dict[str, dict] = {}
        for L, m in small_f32_map.items():
            L = int(L)
            kind = self.kind_of(spec, L)
            if kind in by_kind and by_kind[kind] != m:
                raise ValueError(
                    f"layer {L} has different float32 slab offsets from another "
                    f"{kind} layer; the rolled loop assumes they match"
                )
            by_kind[kind] = m
        self.f = by_kind

    @staticmethod
    def kind_of(spec, L: int) -> str:
        if L == spec.mtp_layer_idx:
            return "mtp"
        a = "kda" if spec.layer_types[L] == "linear_attention" else "dsa"
        return f"{a}_{spec.mlp_layer_types[L]}"

    def get(self, ref, tag):
        off, nrows, shape = self.m[tag]
        n = 1
        for d in shape:
            n *= d
        return ref[off : off + nrows].reshape(-1)[:n].reshape(shape)

    def getf(self, ref, kind, tag):
        """Rank-2 on purpose: rank-1 slices feed shape casts that do not lower."""
        off, n = self.f[kind][tag]
        return ref[0:1, off : off + n]


class _Half:
    """One half of a two-slot VMEM buffer, chosen by `i`, indexed like a ref."""

    def __init__(self, buf):
        self.buf, self.i = buf, 0

    def __getitem__(self, idx):
        return self.buf.at[self.i][idx]


def dsa_scale_widths(spec, tp):
    """Columns of a DSA layer's scale row: [q_a | kv_a], q_b, o."""
    return (
        spec.q_lora_rank + spec.kv_lora_rank,
        spec.num_attention_heads // tp * spec.qk_head_dim,
        spec.hidden_size,
    )


def dense_scale_widths(spec, tp):
    """Columns of a dense-MLP layer's scale row: gate_up, down."""
    return 2 * spec.intermediate_size // tp, spec.hidden_size


def proj_scale_cols(spec, tp):
    return max(sum(dsa_scale_widths(spec, tp)), sum(dense_scale_widths(spec, tp)))


def km_blocks(K, N, rows, tile_n):
    """Column blocks per K-major slot: the most [K, tile_n] blocks that fit `rows` and divide N."""
    k = rows // K
    while k > 1 and N % (tile_n * k):
        k -= 1
    return k


def pack_kmajor(w, rows, tile_n):
    """[L, N, K] -> K-major ring slots [L, n, rows, tile_n]; a slot is one contiguous copy."""
    L, N, K = w.shape
    k = km_blocks(K, N, rows, tile_n)
    if k < 1 or N % (tile_n * k):
        raise ValueError(f"cannot pack [{N}, {K}] into [{rows}, {tile_n}] slots")
    n = N // (tile_n * k)
    out = (
        w.transpose(0, 2, 1)
        .reshape(L, K, n, k, tile_n)
        .transpose(0, 2, 3, 1, 4)
        .reshape(L, n, k * K, tile_n)
    )
    if k * K < rows:
        out = jnp.pad(out, ((0, 0), (0, 0), (0, rows - k * K), (0, 0)))
    return out


def pack_slots(w, tile_rows, hidden):
    """[L, out, in] -> [L, n, tile_rows, hidden]: k = hidden // in row tiles side by side."""
    L, out, inn = w.shape
    k = hidden // inn
    n = out // (tile_rows * k)
    return (
        w.reshape(L, n, k, tile_rows, inn)
        .transpose(0, 1, 3, 2, 4)
        .reshape(L, n, tile_rows, k * inn)
    )


def _dma(src, dst, sem):
    cp = pltpu.make_async_copy(src, dst, sem)
    cp.start()
    cp.wait()


def pick_tile(out_dim: int, want: int) -> int:
    """Largest divisor of `out_dim` that is at most `want` and sublane-aligned."""
    for d in range(min(want, out_dim), 0, -8):
        if out_dim % d == 0:
            return d
    return out_dim


# Up to this many rows an all-reduce is one exchange of whole rows (each chip sums all
# partials) instead of a reduce-scatter and an all-gather; same sums.
ONESHOT_ROWS = 8


def _flags(cfg: KernelConfig):
    return (cfg.fp8_kda, cfg.ch_experts, cfg.km_cols, cfg.km_slots)


def kda_group(cfg: KernelConfig) -> int:
    """Requests per batched KDA pass (token-major [n, H, Dk, Dv] updates, up to 4);
    0: the per-request loop."""
    g = min(cfg.n_req, 4)
    return g if g > 1 else 0


# Pools per score row: the selection mask is (Q, rows, POOL_ROW), one lane per pool.
POOL_ROW = 128
MK_ABL = os.environ.get("MK_ABL", "")  # trace-time ablation knobs (debug only)


def score_rows(n_rows, tp, cfg):
    """Score / mask rows held per chip: every row, or under context parallel the chip's
    share plus two top-k chunks of slack (the share starts inside a chunk). When the
    pooled record cache is sharded (index_shards == tp), each chip's share starts at row 0."""
    if not cfg.context_parallel or "allown" in MK_ABL or "bigrc" in MK_ABL:
        return n_rows
    ch = min(n_rows, 64)
    if cfg.index_shards > 1:
        own = (n_rows + cfg.index_shards - 1) // cfg.index_shards
        return min(n_rows, ((own + ch - 1) // ch) * ch)
    return min(n_rows, ((n_rows + tp - 1) // tp + 7) // 8 * 8 + 2 * ch)


# Rows of the nope pool one gathered block holds (an 8-row u32 tile: DMAs into VMEM
# slices must be tile-aligned), so a block holds BLOCK_ROWS // kpool pools.
BLOCK_ROWS = 8


def q_rows(cfg: KernelConfig) -> int:
    """Rows per request of the per-request buffers: n_query padded to a sublane tile."""
    return -(-cfg.n_query // 8) * 8


def cp_pads(cfg: KernelConfig) -> int:
    """CP exchange pads: queries, selected scores, attention partials, with a split
    latent cache the selected-pool lists, and with cp_batch every request's scores."""
    return 5 if cp_batched(cfg) else 4 if cfg.mla_shards > 1 else 3


def cp_batched(cfg: KernelConfig) -> bool:
    return cfg.index_shards > 1 and cfg.cp_batch_rows > 0 and cfg.n_req > 1


def scan_tiles(cfg: KernelConfig) -> int:
    """Local record tiles fetched per ring slot and scored in one pass."""
    return 4 if cp_batched(cfg) else 1


def cb_dims(spec, layout, cfg: KernelConfig):
    """cp_batch: (rows of the batched score refs, requests x queries padded to 8; local
    score rows they hold)."""
    nr = cfg.max_len // (spec.index_kpool * POOL_ROW)
    held = min(cfg.cp_batch_rows, score_rows(nr, layout.tp, cfg))
    if cfg.index_shards > 1:  # a chip's rows at max_len, in 8-row tiles
        held = min(held, -(-nr // cfg.index_shards // 8) * 8)
    return -(-cfg.rows // 8) * 8, held


def list_rows(spec, cfg: KernelConfig) -> int:
    """Rows of an exchanged selected-pool list: its groups, a count row, whole (8, 128) tiles."""
    return -(-(gather_dims(spec, cfg)[2] + 1) // 8) * 8


def gather_dims(spec, cfg: KernelConfig):
    """(slots per group, rows per group, max groups) of the selected-pool gather."""
    gs = cfg.gather_slots
    n_slots = cfg.n_query * spec.index_select_k + 1  # + the forced tail pool
    ng = (n_slots + gs - 1) // gs + 1
    return gs, gs * BLOCK_ROWS, ng


def scratch_shapes(spec, layout, cfg: KernelConfig):
    FP8_KDA, CH_EXPERTS, KM_TILE, KM_SLOTS = _flags(cfg)
    tp = layout.tp
    H = spec.hidden_size
    qsh = spec.kda_qkv_dim // tp
    hkda = spec.linear_num_heads // tp
    nh = spec.num_attention_heads // tp
    dh = spec.linear_head_dim
    qk, vd, kvl = spec.qk_head_dim, spec.v_head_dim, spec.kv_lora_rank
    idh, hi, kp = spec.index_head_dim, spec.index_n_heads, spec.index_kpool
    moesh = spec.moe_intermediate_size // tp
    TR = cfg.tile_rows
    L = cfg.max_len
    R, Q, B = cfg.rows, cfg.n_query, cfg.n_req
    QR = q_rows(cfg)
    split = cfg.mla_shards > 1 and cfg.index_shards == 1
    TK = cfg.attn_tile
    PT = TK // kp
    slab_rows = layout.small_rows()
    k1 = spec.linear_conv_kernel_dim - 1
    hsh = H // tp

    f8 = jnp.float8_e4m3fn
    u32 = jnp.uint32
    S = cfg.slots if cfg.ring else 1
    BT = dsa_batched(cfg)
    RQ = dsa_rp(cfg, tp)
    NQB, NLB = nqb_rows(spec, layout, cfg, 16), nqb_rows(spec, layout, cfg, 8)
    CB = cp_batched(cfg)
    RB, CBR = cb_dims(spec, layout, cfg)
    KG = kda_group(cfg)
    # Positional: the order must match the kernel's scratch arguments.
    return [
        pltpu.VMEM((1 if cfg.single_slab else 2, slab_rows, H), BF16),
        pltpu.VMEM((2, 1, H), F32),
        # Each ring has its own semaphore array: two in-flight DMAs must not share a semaphore.
        pltpu.VMEM((KM_SLOTS, H, KM_TILE), BF16),
        (
            pltpu.VMEM((S, H, 2 * moesh), f8)
            if CH_EXPERTS
            else pltpu.VMEM((S, max(TR, 2 * moesh), H), f8)
        ),
        (
            pltpu.VMEM((S, moesh, H), f8)
            if CH_EXPERTS
            else pltpu.VMEM((S, H, max(moesh, 128)), f8)
        ),
        pltpu.VMEM((S, 1, 2 * moesh) if CH_EXPERTS else (1, 1, 128), F32),
        pltpu.VMEM((S, 1, H) if CH_EXPERTS else (1, 1, 128), F32),
        # A request's KDA state lands in st / cv3 (st, stq: views of the arena); each
        # query's state is then checkpointed from stq / cvq: the delta rule cannot be undone.
        # Conv state in the pool's channels-last [K-1, 1, C] form.
        pltpu.VMEM((k1, 1, 3 * qsh) if not KG else (1, 1, 128), F32),
        pltpu.VMEM((2, k1, 1, 3 * qsh) if not KG else (1, 1, 1, 128), F32),
        # One group of gathered nope word rows, and one tile of pooled records.
        pltpu.VMEM((arena_rows(spec, layout, cfg), 128), F32),
        pltpu.VMEM(
            (
                cfg.rec_slots,
                scan_tiles(cfg) * PT // PL.WORD_BYTES,
                PL.record_bytes(idh),
            ),
            u32,
        ),
        pltpu.VMEM((32, 2 * idh), BF16),
        # Scores / selection mask: one row per 128 pools, whatever the scan tile.
        pltpu.VMEM((Q, score_rows(L // (kp * POOL_ROW), tp, cfg), POOL_ROW), F32),
        # Context parallel: the selection mask kept apart from the scores, and one
        # [rows, H/tp] block staged for the cross-chip exchanges.
        pltpu.VMEM(
            (Q, score_rows(L // (kp * POOL_ROW), tp, cfg), POOL_ROW)
            if cfg.context_parallel
            else (1, 8, 128),
            F32,
        ),
        # When CH_EXPERTS & ring & 2*moesh==kvl, kvb (5.5 MiB, DSA-only) aliases r8a (MoE-only).
        pltpu.VMEM(
            (8, 128)
            if (
                CH_EXPERTS
                and cfg.ring
                and 2 * moesh == kvl
                and S * (H // 2) >= nh * (qk + vd)
            )
            else (nh * (qk + vd), kvl),
            BF16,
        ),
        pltpu.VMEM((1, qsh), F32),
        pltpu.VMEM((1, 3 * qsh + H), F32),
        pltpu.VMEM((spec.linear_conv_kernel_dim, 1, 3 * qsh), BF16),
        pltpu.VMEM((hkda, H), BF16),
        pltpu.VMEM((1, hkda), F32),
        pltpu.VMEM((spec.n_routed_experts // (2 if cfg.split_router else 1), H), BF16),
        pltpu.VMEM((1, H), BF16),
        # Collectives: partials travel as bf16 column blocks to their owner (reduce-scatter),
        # the bf16 totals come back by all-gather; pads hold one H/tp block per peer.
        pltpu.VMEM((2, tp, R, hsh), BF16),
        pltpu.VMEM((2, tp, R, hsh), BF16),
        pltpu.VMEM((R, hsh), BF16),
        pltpu.VMEM((R, H), BF16),
        pltpu.VMEM((8 if cfg.embed_2d else 1, H // layout.tp), BF16),
        pltpu.VMEM((1, proj_scale_cols(spec, tp)), F32),
        # Exact-size blockwise scale buffers (unused under CH_EXPERTS; reclaiming 5.76 MiB VMEM).
        pltpu.VMEM(
            (1, 128) if CH_EXPERTS else (max(1, 2 * moesh // 128), H // 128), F32
        ),
        pltpu.VMEM((1, 128) if CH_EXPERTS else (H // 128, max(1, moesh // 128)), F32),
        pltpu.VMEM(
            (1, 1, 128)
            if CH_EXPERTS
            else (spec.n_routed_experts, 2 * moesh // 128, H // 128),
            F32,
        ),
        pltpu.VMEM(
            (1, 1, 128)
            if CH_EXPERTS
            else (spec.n_routed_experts, H // 128, max(1, moesh // 128)),
            F32,
        ),
        # Phase-aliased per-request f32 arena shared by mutually exclusive KDA, DSA, and MoE
        # phases: KDA (qkvb + fgb2 + ysb = 6*qsh cols), DSA (qallb + attb + nkvb + nrawb),
        # MoE (macc: [R_pad, H]).
        pltpu.VMEM((B * QR, max(6 * qsh, nh * qk + nh * vd + kvl + 2 * idh, H)), F32),
        pltpu.VMEM((R * hi, idh), F32),
        pltpu.VMEM((B, QR, hi), F32),
        pltpu.VMEM((B, QR, hkda), F32),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
        # Collective send / receive semaphores per (reduce-scatter, all-gather, one-shot) and
        # parity: byte counts of a peer's next round must not satisfy this round's waits.
        pltpu.SemaphoreType.DMA((3, 2)),
        pltpu.SemaphoreType.DMA((3, 2)),
        pltpu.SemaphoreType.DMA((KM_SLOTS,)),
        pltpu.SemaphoreType.DMA((S,)),
        pltpu.SemaphoreType.DMA((S,)),
        pltpu.SemaphoreType.DMA((6 + max(2, cfg.rec_slots),)),
        pltpu.SemaphoreType.DMA((8,)),
        pltpu.SemaphoreType.DMA((8 * S,)),
        pltpu.SemaphoreType.DMA((2, 2)),
        pltpu.SemaphoreType.DMA((2, S)),
        pltpu.SemaphoreType.DMA((2, 2)),
        # Selected pools per group as (pool << n_query | query bits); the SMEM copy addresses
        # the DMAs.
        pltpu.VMEM((gather_dims(spec, cfg)[2], 128), jnp.int32),
        pltpu.SMEM((gather_dims(spec, cfg)[2], 128), jnp.int32),
        pltpu.SemaphoreType.DMA((1,)),
        # Context parallel exchange pads, one slot per peer and parity: every chip's absorbed
        # queries for one request's heads (bf16, per request), the selected scores (f32), and
        # the attention partials addressed to each head owner (f32: acc rows, then m and l rows).
        pltpu.VMEM(
            (2, tp, nh * Q, kvl) if cfg.context_parallel else (1, 1, 16, 128), BF16
        ),
        pltpu.VMEM((2, tp, QR, hsh) if cfg.context_parallel else (1, 1, 8, 128), F32),
        pltpu.VMEM(
            (2, tp, cp_att_rows(nh, Q), kvl)
            if cfg.context_parallel
            else (1, 1, 8, 128),
            F32,
        ),
        # Staged partials, block d in columns [d * kvl, (d + 1) * kvl): a remote DMA takes a
        # column slice of a 2-D source, not a leading index of a 3-D one.
        pltpu.VMEM(
            (cp_att_rows(nh, Q), tp * kvl) if cfg.context_parallel else (8, 128), F32
        ),
        pltpu.VMEM((nh * Q, kvl) if cfg.context_parallel else (16, 128), BF16),
        pltpu.VMEM((QR, hsh) if cfg.context_parallel else (8, 128), F32),
        pltpu.SemaphoreType.DMA((cp_pads(cfg), 2, 3)),
        # One round counter per pad: parity must alternate between consecutive rounds on
        # a pad, and a loop body traced once cannot alternate a static parity.
        pltpu.SMEM((cp_pads(cfg),), jnp.int32),
        # Split latent cache: every chip's selected-pool list (groups, then a count row),
        # and this chip's copy to send; each chip keeps the pools at its own offsets.
        pltpu.VMEM(
            (2, tp, list_rows(spec, cfg), 128) if split else (1, 1, 8, 128), jnp.int32
        ),
        pltpu.VMEM((list_rows(spec, cfg), 128) if split else (8, 128), jnp.int32),
        # The page table staged from HBM into SMEM: every request's when the step's DSA reads
        # across requests (staged once), else one request's (32 KiB at L=1M, O(1) in B).
        pltpu.SMEM((B if tab_whole(cfg) else 1, cfg.pages_per_seq), jnp.int32),
        # Small constant-size VMEM staging buffers for HBM I/O (o_npk, and unaligned streams);
        # cp_batch keeps every request's closing-pool keys here for its batched scoring.
        pltpu.VMEM((B if cp_batched(cfg) else 1, 8, idh), F32),
        pltpu.VMEM((min(R * spec.hc_mult, 8), H) if (R % 8 != 0) else (1, 128), BF16),
        pltpu.VMEM(
            ((R * spec.hc_mult) % 8, H)
            if (R % 8 != 0 and R * spec.hc_mult > 8 and (R * spec.hc_mult) % 8 != 0)
            else (1, 128),
            BF16,
        ),
        # One-shot all-reduce pads: every chip's whole bf16 partial rows, per parity.
        pltpu.VMEM((2, tp, R, H) if R <= ONESHOT_ROWS else (1, 1, 8, 128), BF16),
        # A MoE layer's union expert ids, staged to SMEM once for the per-entry DMA addresses.
        pltpu.VMEM((8, moe_sel_cols(spec)), jnp.int32),
        pltpu.SMEM((8, moe_sel_cols(spec)), jnp.int32),
        pltpu.SemaphoreType.DMA((1,)),
        # dsa_batch: each request's raw rows (prefetched at layer start), its absorbed
        # queries and its attention latents (rows h * Q + qi), and the requests' first
        # global record tiles (B + 1 words).
        pltpu.VMEM((B, 32, 2 * idh) if BT else (1, 8, 128), BF16),
        pltpu.VMEM(
            (B, nqb_rows(spec, layout, cfg, 16), kvl) if BT else (1, 16, 128), BF16
        ),
        pltpu.VMEM(
            (B, nqb_rows(spec, layout, cfg, 8), kvl) if BT else (1, 8, 128), F32
        ),
        pltpu.SMEM((max(16, B + 1),), jnp.int32),
        # dsa_rp (two parities): every chip's absorbed queries of this chip's request, the
        # latents of this chip's heads from every request's chip, and this chip's latents
        # of its request for every chip's heads (block s for chip s).
        pltpu.VMEM((2, tp, NQB, kvl) if RQ else (1, 1, 16, 128), BF16),
        pltpu.VMEM((2, tp, NLB, kvl) if RQ else (1, 1, 8, 128), F32),
        pltpu.VMEM((tp * NLB, kvl) if RQ else (8, 128), F32),
        # cp_batch: every request's local scores, then its selected scores with -inf elsewhere
        # (rows b * Q + qi), their selected scores to send, and every chip's copy (two parities).
        pltpu.VMEM((RB, CBR, POOL_ROW) if CB else (1, 8, 128), F32),
        pltpu.VMEM((RB, hsh) if CB else (8, 128), F32),
        pltpu.VMEM((2, tp, RB, hsh) if CB else (1, 1, 8, 128), F32),
        # Batched KDA: each request's conv window (K-1 state rows, then its Q new rows; a
        # query's conv checkpoint is K-1 consecutive rows), and per row (token-major, then
        # request) q, k, v, decay, beta as [heads, head_dim] tiles.
        pltpu.VMEM((KG, k1 + Q, 1, 3 * qsh) if KG else (1, 1, 1, 128), F32),
        pltpu.VMEM((5, R, hkda, dh) if KG else (1, 1, 8, 128), F32),
    ]


def moe_sel_cols(spec) -> int:
    """Lanes of the staged union expert ids: every expert, whole 128-lane tiles."""
    return -(-spec.n_routed_experts // 128) * 128


def nqb_rows(spec, layout, cfg, tile):
    """Rows of a request's (head, query) block, padded to `tile`."""
    nh = spec.num_attention_heads // layout.tp
    return -(-nh * cfg.n_query // tile) * tile


def tab_whole(cfg) -> bool:
    """Whether the step stages every request's page table (DSA reads across requests)."""
    return dsa_batched(cfg) or cp_batched(cfg)


def dsa_batched(cfg) -> bool:
    return cfg.dsa_batch and not cfg.context_parallel


def dsa_rp(cfg, tp) -> bool:
    """Batched DSA with 2..tp requests: when a live request is past dense_tokens, chip r
    selects and attends request r with every chip's heads (two exchanges per layer)."""
    return dsa_batched(cfg) and 1 < cfg.n_req <= tp


def arena_rows(spec, layout, cfg):
    """f32 [rows, 128] shared by phases that never overlap: the DSA gathered-pool
    blocks, or the KDA state copies (stq, st) and the f/g gate weights (fgb)."""
    tp = layout.tp
    hkda, dh = spec.linear_num_heads // tp, spec.linear_head_dim
    qsh = spec.kda_qkv_dim // tp
    if dh != 128 or (2 * qsh * dh * 2) % (128 * 4):
        raise ValueError("arena views need linear_head_dim == 128")
    KG = kda_group(cfg)
    # per request: one state copy + two checkpoint slots; batched: two state buffers per request
    kda = (2 * KG if KG else 3) * hkda * dh + (2 * qsh * dh * 2) // (128 * 4)
    return max(2 * gather_dims(spec, cfg)[1], kda)


def cp_att_rows(nh, q):
    """Rows of one attention-partials block: nh * q accumulator rows, then m and l rows."""
    return (nh * q + 2 + 7) // 8 * 8


def build(spec, layout, cfg: KernelConfig, slab: SlabIndex):
    FP8_KDA, CH_EXPERTS, KM_TILE, KM_SLOTS = _flags(cfg)
    tp = layout.tp
    H = spec.hidden_size
    N = spec.hc_mult
    hsh = H // tp
    qsh = spec.kda_qkv_dim // tp
    hkda = spec.linear_num_heads // tp
    dh = spec.linear_head_dim
    nh = spec.num_attention_heads // tp
    qk, vd, kvl = spec.qk_head_dim, spec.v_head_dim, spec.kv_lora_rank
    idh, hi, kp = spec.index_head_dim, spec.index_n_heads, spec.index_kpool
    moesh = spec.moe_intermediate_size // tp
    ffnsh = spec.intermediate_size // tp
    blk = spec.weight_block_size
    eps = spec.rms_norm_eps
    kexp, nexp = spec.num_experts_per_tok, spec.n_routed_experts
    Lcap = cfg.max_len
    selk = spec.index_select_k
    f8 = jnp.float8_e4m3fn
    n_layers = cfg.layers(spec)
    Q, B, R = cfg.n_query, cfg.n_req, cfg.rows
    ps, PPS = cfg.page_size, cfg.pages_per_seq
    n_dsa, n_kda = len(spec.dsa_layers), len(spec.kda_layers)
    rec_bytes = PL.record_bytes(idh)
    RPP = ps // kp  # pooled records per page
    if kvl != PL.NOPE_BYTES:
        raise ValueError(f"kv_lora_rank={kvl}: the nope pool holds 512-byte tokens")
    MS = cfg.mla_shards
    TABW = tab_whole(cfg)
    SUB = ps // MS  # tokens of every page a rank's nope pool holds
    if MS > 1 and (not cfg.context_parallel or MS != tp):
        raise ValueError(
            f"a latent cache split {MS} ways needs context parallel DSA over all {tp} chips"
        )
    pools_sub, pools_pg = SUB // kp, ps // kp
    IS = cfg.index_shards > 1
    if IS and (cfg.index_shards != MS or MS != tp):
        raise ValueError(
            f"an index-key cache split {cfg.index_shards} ways needs the latent cache "
            f"split the same {tp} ways"
        )
    if MS > 1 and (
        ps % MS
        or SUB % BLOCK_ROWS
        or SUB % kp
        or pools_sub & (pools_sub - 1)
        or pools_pg & (pools_pg - 1)
    ):
        raise ValueError(
            f"page {ps} split {MS} ways: a share must hold whole {BLOCK_ROWS}-row blocks "
            f"and a power of two of {kp}-token pools"
        )

    def kernel(
        tok_ref,
        pos_ref,
        meta_ref,
        tab_ref,
        srow_ref,
        ckrow_ref,
        ksc_ref,
        in_streams,
        w_embed,
        w_lm,
        w_fnorm,
        w_smalls,
        w_smallsf,
        w_kqkv,
        w_ko,
        w_kfg,
        w_kdt,
        w_kconv,
        w_kb,
        w_ka_log,
        w_qakv,
        w_qb,
        w_kvb,
        w_do,
        w_dsc,
        w_iwq,
        w_router,
        w_egu,
        w_egus,
        w_edn,
        w_edns,
        w_sgu,
        w_sgus,
        w_sdn,
        w_sdns,
        w_dgu,
        w_ddn,
        w_dnsc,
        w_ksc,
        p_nope,
        p_raw,
        p_rec,
        p_tmp,
        p_cnv,
        o_logits,
        o_hidden,
        o_nkv,
        o_nraw,
        o_npk,
        sm2,
        smf2,
        rbf,
        r8a,
        r8d,
        egsr,
        edsr,
        cv3,
        cvq,
        arena,
        rkw,
        rawb,
        scr,
        mskb,
        kvb,
        dtv,
        ksc,
        cwv,
        bpv,
        alv,
        rtr,
        fnv,
        rsb,
        agb,
        agsrc,
        sendb,
        embv,
        psc,
        s_sgu,
        s_sdn,
        egs,
        eds,
        req_f32,
        iqb,
        hwb,
        btb,
        sem,
        sem2,
        ssem,
        rsem,
        sbf,
        s8a,
        s8d,
        sgrp,
        sem_async,
        sbfn,
        sslab,
        s8s,
        sck,
        gidx,
        gsm,
        gsem,
        cpq,
        cpsc,
        cpatt,
        cpsrc,
        cpqsrc,
        cpscsrc,
        cpsem,
        cpctr,
        cpgl,
        cpglsrc,
        tab_sm,
        stg_npk,
        stg_s8,
        stg_s4,
        osb,
        msel,
        msel_s,
        msem,
        rawbb,
        qabsb,
        latb,
        dsm,
        qx,
        lx,
        lstg,
        bscr,
        bsrc,
        bx,
        cwin,
        kpre,
    ):
        me = jax.lax.axis_index(AXIS)
        sm, smf = _Half(sm2), _Half(smf2)
        # Phase-exclusive views of the arena: DSA gathers into kvw; KDA keeps its state in
        # stq / st and its gate weights in fgb. Every DMA into them is waited in its phase.
        GR_ = gather_dims(spec, cfg)[1]
        kvw = arena.at[pl.ds(0, 2 * GR_)].bitcast(jnp.uint32).reshape(2, GR_, 128)
        stq = arena.at[pl.ds(0, 2 * hkda * dh)].reshape(2, hkda, dh, dh)
        st = arena.at[pl.ds(2 * hkda * dh, hkda * dh)].reshape(hkda, dh, dh)
        KG = kda_group(cfg)
        # Batched KDA: states of a request group, ping-pong by query parity.
        stB = (
            arena.at[pl.ds(0, 2 * KG * hkda * dh)].reshape(2, KG, hkda, dh, dh)
            if KG
            else None
        )
        fgb = arena.at[pl.ds((2 * KG if KG else 3) * hkda * dh, qsh)].bitcast(BF16)
        if (
            CH_EXPERTS
            and cfg.ring
            and 2 * moesh == kvl
            and cfg.slots * (H // 2) >= nh * (qk + vd)
        ):
            kvb = (
                r8a.reshape(cfg.slots * H, 2 * moesh)
                .bitcast(BF16)
                .at[pl.ds(0, nh * (qk + vd)), :]
            )
        # Phase-exclusive views of req_f32 (KDA, DSA, and MoE never overlap).
        req_3d = req_f32.reshape(B, q_rows(cfg), req_f32.shape[1])
        qkvb = req_3d.at[:, :, pl.ds(0, 3 * qsh)]
        fgb2 = req_3d.at[:, :, pl.ds(3 * qsh, 2 * qsh)]
        ysb = req_3d.at[:, :, pl.ds(5 * qsh, qsh)]
        qallb = req_3d.at[:, :, pl.ds(0, nh * qk)]
        attb = req_3d.at[:, pl.ds(0, 8), pl.ds(nh * qk, nh * vd)].bitcast(BF16)
        nkvb = req_3d.at[:, pl.ds(0, 8), pl.ds(nh * qk + nh * vd, kvl)].bitcast(BF16)
        nrawb = req_3d.at[
            :, pl.ds(0, 8), pl.ds(nh * qk + nh * vd + kvl, 2 * idh)
        ].bitcast(BF16)
        R_pad = -(-R // 8) * 8
        macc = req_f32.at[pl.ds(0, R_pad), pl.ds(0, H)]
        if cfg.context_parallel:
            for i in range(cp_pads(cfg)):
                cpctr[i] = jnp.int32(0)  # SMEM scratch starts undefined
        elif dsa_rp(cfg, tp):
            cpctr[0] = jnp.int32(0)  # request-parallel exchanges: queries on pad 0,
            cpctr[1] = jnp.int32(0)  # latents on pad 1

        SLAB1 = cfg.single_slab

        def slab_copies(L, par, part=slice(None)):
            sl = 0 if SLAB1 else par
            cps = [
                lambda: pltpu.make_async_copy(
                    w_smalls.at[L], sm2.at[sl], sslab.at[par, 0]
                ),
                lambda: pltpu.make_async_copy(
                    w_smallsf.at[L], smf2.at[par], sslab.at[par, 1]
                ),
            ]
            return [mk() for mk in cps[part]]

        # Each pad slot has one writer per round: never clear the pad locally, as a peer's
        # DMA may land first. Pads alternate on a static parity: a peer is at most one round
        # ahead, and each loop body runs an even number of collectives.
        collective = [0]
        if hsh % KM_TILE:
            raise ValueError(f"km tile {KM_TILE} must divide the H/tp block {hsh}")

        def _parity():
            par = collective[0] % 2
            collective[0] += 1
            return par

        def rs_piece(par, lo, hi, cps):
            """Send columns [lo, hi) of `sendb` (one owner's block) to the owner's pad slot `me`."""
            d = lo // hsh
            if hi > (d + 1) * hsh:
                raise ValueError(f"columns [{lo}, {hi}) straddle owner blocks of {hsh}")
            src = sendb.at[:, pl.ds(lo, hi - lo)]
            dst = rsb.at[par, me, :, pl.ds(lo - d * hsh, hi - lo)]
            local = pltpu.make_async_copy(src, dst, sem)
            remote = pltpu.make_async_remote_copy(
                src_ref=src,
                dst_ref=dst,
                send_sem=ssem.at[0, par],
                recv_sem=rsem.at[0, par],
                device_id=d,
            )
            pl.when(me == d)(local.start)
            pl.when(me != d)(remote.start)
            cps.append((d, local, remote))

        def rs_send(par, c0, width, cps):
            """Columns [c0, c0 + width) of `sendb`, split at owner-block boundaries."""
            for d in range(tp):
                lo, hi = max(c0, d * hsh), min(c0 + width, (d + 1) * hsh)
                if lo < hi:
                    rs_piece(par, lo, hi, cps)

        def rs_finish(par, cps):
            """Wait the round's pieces; -> this rank's f32 column block [R, hsh]."""
            for d, local, remote in cps:
                pl.when(me == d)(local.wait)
                pl.when(me != d)(remote.wait)
            return jnp.sum(rsb[par].astype(F32), axis=0)

        def ag_round(par, src):
            """`src` [R, hsh] bf16 on each rank -> [R, H] bf16 in mesh rank order."""
            cps = [pltpu.make_async_copy(src, agb.at[par, me], sem)]
            for d in range(1, tp):
                cps.append(
                    pltpu.make_async_remote_copy(
                        src_ref=src,
                        dst_ref=agb.at[par, me],
                        send_sem=ssem.at[1, par],
                        recv_sem=rsem.at[1, par],
                        device_id=jax.lax.rem(me + d, tp),
                    )
                )
            for cp in cps:
                cp.start()
            for cp in cps:
                cp.wait()
            return jnp.concatenate([agb[par, d] for d in range(tp)], axis=1)

        def allgather(rows):
            """[R, hsh] on each device -> [R, H] f32 in mesh rank order."""
            agsrc[...] = rows.astype(BF16)
            return ag_round(_parity(), agsrc).astype(F32)

        def oneshot(par):
            """`sendb` to every chip's pad slot `me`; -> the f32 sum of all chips' rows,
            in rank order as the owners of a reduce-scatter sum them."""
            cps = []
            for d in range(tp):
                local = pltpu.make_async_copy(sendb, osb.at[par, me], sem)
                remote = pltpu.make_async_remote_copy(
                    src_ref=sendb,
                    dst_ref=osb.at[par, me],
                    send_sem=ssem.at[2, par],
                    recv_sem=rsem.at[2, par],
                    device_id=d,
                )
                pl.when(me == d)(local.start)
                pl.when(me != d)(remote.start)
                cps.append((d, local, remote))
            for d, local, remote in cps:
                pl.when(me == d)(local.wait)
                pl.when(me != d)(remote.wait)
            return jnp.sum(osb[par].astype(F32), axis=0)

        def allreduce(rows):
            """[r, H] partial sums on each device -> [r, H] totals (bf16-rounded, as serving's)."""
            with _scope("allreduce"):
                par = _parity()
                if rows.shape[0] != R:
                    rows = jnp.pad(rows, ((0, R - rows.shape[0]), (0, 0)))
                sendb[...] = rows.astype(BF16)
                if R <= ONESHOT_ROWS:
                    tot = oneshot(par).astype(BF16).astype(F32)
                    return tot[: rows.shape[0]]
                cps = []
                rs_send(par, 0, H, cps)
                agsrc[...] = rs_finish(par, cps).astype(BF16)
                return ag_round(par, agsrc).astype(F32)[: rows.shape[0]]

        def cp_exchange(src_of, dst, pad):
            """One round on CP pad `pad`: src_of(d) lands in dst[par, me] on chip d; -> par.
            A peer is at most one round ahead on a pad, so two parities suffice."""
            par, cps = cp_exchange_start(src_of, dst, pad)
            cp_exchange_wait(cps)
            return par

        def cp_exchange_wait(cps):
            for d, local, remote in cps:
                pl.when(me == d)(local.wait)
                pl.when(me != d)(remote.wait)

        def cp_exchange_start(src_of, dst, pad):
            n = cpctr[pad]
            par = jax.lax.rem(n, dst.shape[0])  # pads with one slot never alternate
            cpctr[pad] = n + 1
            cps = cp_exchange_copies(src_of, dst, pad, par)
            for d, local, remote in cps:
                pl.when(me == d)(local.start)
                pl.when(me != d)(remote.start)
            return par, cps

        def cp_exchange_copies(src_of, dst, pad, par):
            """The round's copies on pad `pad`, parity `par` (rebuilt to wait a round later)."""
            cps = []
            for d in range(tp):
                src = src_of(d)
                local = pltpu.make_async_copy(
                    src, dst.at[par, me], cpsem.at[pad, par, 0]
                )
                remote = pltpu.make_async_remote_copy(
                    src_ref=src,
                    dst_ref=dst.at[par, me],
                    send_sem=cpsem.at[pad, par, 1],
                    recv_sem=cpsem.at[pad, par, 2],
                    device_id=d,
                )
                cps.append((d, local, remote))
            return cps

        S = cfg.slots if cfg.ring else 1

        def _warm(n_tiles, make_copy):
            """Start a stream's first transfers early; then run the stream with `warmed=True`."""
            for t in range(min(KM_SLOTS - 1, n_tiles)):
                make_copy(t).start()

        def _next(t, n_tiles, make_copy):
            # Called after tile t's wait, which orders this refill of tile t - 1's slot after
            # tile t - 1's reads; KM_SLOTS - 1 tiles then stream while tile t computes.
            if t + KM_SLOTS - 1 < n_tiles:
                make_copy(t + KM_SLOTS - 1).start()

        def _stream(n_tiles, make_copy, consume, warmed):
            if not warmed:
                _warm(n_tiles, make_copy)
            outs = []
            for t in range(n_tiles):
                _wait(make_copy(t), "w_wait")
                _next(t, n_tiles, make_copy)
                outs.append(consume(t, t % S))
                sinkhorn_bg()
            return outs

        def km_copies(w, idx, fp8):
            wv = w.bitcast(BF16) if fp8 else w
            n = w.shape[1]

            def mk(s_):
                return pltpu.make_async_copy(
                    wv.at[idx, s_], rbf.at[s_ % KM_SLOTS], sbf.at[s_ % KM_SLOTS]
                )

            return n, mk

        def km_block(s_, j, K_, fp8):
            ring = rbf.at[s_ % KM_SLOTS].bitcast(f8) if fp8 else rbf.at[s_ % KM_SLOTS]
            return ring[pl.ds(j * K_, K_), :]

        def warm_km(w, idx, fp8=False):
            n, mk = km_copies(w, idx, fp8)
            _warm(n, mk)

        def km_k(K_, fp8, n_out):
            """Blocks per ring slot, as pack_kmajor chose for an N = n_out weight."""
            rows = (2 if fp8 else 1) * H
            return rows // K_ if n_out is None else km_blocks(K_, n_out, rows, KM_TILE)

        def mv_km(
            w, idx, K_, x, fp8=False, warmed=False, scale=None, n_out=None, out=None
        ):
            """x [R, K] @ K-major W [K, N] -> [R, N] f32, times the per-channel `scale` if given;
            with `out` (HBM) each column tile is double-buffered through `sendb` to `out`."""
            n, mk = km_copies(w, idx, fp8)
            k = km_k(K_, fp8, n_out)
            xb = x.astype(BF16)

            if out is not None:
                tile_idx = [0]
                prev_cp = [None, None]

                def use_out(s_, sl):
                    for j in range(k):
                        part = jnp.dot(
                            xb, km_block(s_, j, K_, fp8), preferred_element_type=F32
                        )
                        c = s_ * k + j
                        slot = tile_idx[0] % 2
                        if prev_cp[slot] is not None:
                            prev_cp[slot].wait()
                        buf = sendb.at[:, pl.ds(slot * KM_TILE, KM_TILE)]
                        buf[...] = part.astype(out.dtype)
                        cp = pltpu.make_async_copy(
                            buf,
                            out.at[:, pl.ds(c * KM_TILE, KM_TILE)],
                            sck.at[slot, 0],
                        )
                        cp.start()
                        prev_cp[slot] = cp
                        tile_idx[0] += 1
                    return None

                _stream(n, mk, use_out, warmed)
                for cp in prev_cp:
                    if cp is not None:
                        cp.wait()
                return None

            def use(s_, sl):
                parts = [
                    jnp.dot(xb, km_block(s_, j, K_, fp8), preferred_element_type=F32)
                    for j in range(k)
                ]
                return jnp.concatenate(parts, axis=1)

            parts = _stream(n, mk, use, warmed)
            res = jnp.concatenate(parts, axis=1)
            return res if scale is None else res * scale

        def mv_km_allreduce(w, idx, K_, x, fp8=False, warmed=False, scale=None):
            """allreduce(mv_km(...)), each slot's columns sent to their owner as computed;
            up to ONESHOT_ROWS rows, one exchange of whole rows after the last slot."""
            one = R <= ONESHOT_ROWS
            n, mk = km_copies(w, idx, fp8)
            k = km_k(K_, fp8, H)
            xb = x.astype(BF16)
            par, cps = _parity(), []
            if not warmed:
                _warm(n, mk)
            for s_ in range(n):
                _wait(mk(s_), "w_wait")
                _next(s_, n, mk)
                for j in range(k):
                    c = s_ * k + j
                    part = jnp.dot(
                        xb, km_block(s_, j, K_, fp8), preferred_element_type=F32
                    )
                    if scale is not None:
                        part = part * scale[:, c * KM_TILE : (c + 1) * KM_TILE]
                    sendb[:, pl.ds(c * KM_TILE, KM_TILE)] = part.astype(BF16)
                sinkhorn_bg()
                if not one:
                    rs_send(par, s_ * k * KM_TILE, k * KM_TILE, cps)
            with _scope("allreduce"):
                if one:
                    return oneshot(par).astype(BF16).astype(F32)[: x.shape[0]]
                agsrc[...] = rs_finish(par, cps).astype(BF16)
                return ag_round(par, agsrc).astype(F32)[: x.shape[0]]

        def load_hbm_rows(src_hbm):
            """Load [M, H] bf16 from HBM `src_hbm` via `sendb` (or tiny tail staging)."""
            M = src_hbm.shape[0]
            if M == R:
                _dma(src_hbm, sendb, sem)
                return sendb[...]
            if R % 8 == 0 and M % R == 0:
                parts = []
                for i in range(M // R):
                    _dma(src_hbm.at[pl.ds(i * R, R)], sendb, sem)
                    parts.append(sendb[...])
                return jnp.concatenate(parts, axis=0)
            if M <= 8:
                _dma(src_hbm, stg_s8, sem)
                return stg_s8[...]
            n8, rem = M // 8, M % 8
            parts = []
            for i in range(n8):
                _dma(src_hbm.at[pl.ds(i * 8, 8)], stg_s8, sem)
                parts.append(stg_s8[...])
            if rem:
                _dma(src_hbm.at[pl.ds(n8 * 8, rem)], stg_s4, sem)
                parts.append(stg_s4[...])
            return jnp.concatenate(parts, axis=0)

        def store_hbm_rows(val, dst_hbm):
            """Store [M, H] bf16 into HBM `dst_hbm` via `sendb` (or tiny tail staging)."""
            M = val.shape[0]
            if M == R:
                sendb[...] = val
                _dma(sendb, dst_hbm, sem)
                return
            if R % 8 == 0 and M % R == 0:
                for i in range(M // R):
                    sendb[...] = val[i * R : (i + 1) * R]
                    _dma(sendb, dst_hbm.at[pl.ds(i * R, R)], sem)
                return
            if M <= 8:
                stg_s8[...] = val
                _dma(stg_s8, dst_hbm, sem)
                return
            n8, rem = M // 8, M % 8
            for i in range(n8):
                stg_s8[...] = val[i * 8 : (i + 1) * 8]
                _dma(stg_s8, dst_hbm.at[pl.ds(i * 8, 8)], sem)
            if rem:
                stg_s4[...] = val[n8 * 8 :]
                _dma(stg_s4, dst_hbm.at[pl.ds(n8 * 8, rem)], sem)

        # The residual streams travel as N arrays [R, H]: stream m of every row.
        if cfg.init_streams:
            rows_in = load_hbm_rows(in_streams)
            streams = tuple(
                jnp.concatenate(
                    [rows_in[r * N + m : r * N + m + 1] for r in range(R)], axis=0
                )
                for m in range(N)
            )
        else:
            rows = []
            for r in range(R):
                if cfg.embed_2d:
                    # DMA offsets must be tile-aligned: fetch the token's 8-row tile, pick the row.
                    t8 = tok_ref[r]
                    _dma(
                        w_embed.at[pl.ds(pl.multiple_of((t8 // 8) * 8, 8), 8)],
                        embv,
                        sem,
                    )
                    r8 = jax.lax.broadcasted_iota(jnp.int32, (8, 1), 0)
                    rows.append(
                        jnp.sum(
                            jnp.where(r8 == t8 % 8, embv[...].astype(F32), 0.0),
                            axis=0,
                            keepdims=True,
                        )
                    )
                else:
                    _dma(w_embed.at[tok_ref[r]], embv, sem)
                    rows.append(embv[...].astype(F32))
            emb = allgather(jnp.concatenate(rows, axis=0)).astype(BF16)
            streams = (emb,) * N

        # Deferred Sinkhorn chains [matrix, pairs left]: stepped in DMA waits, drained in combine().
        pending_sinkhorn = []

        def sinkhorn_bg(n=1):
            for _ in range(n):
                for e in pending_sinkhorn:
                    if e[1] > 0:
                        e[0] = K.sinkhorn_step(e[0], spec.hc_eps)
                        e[1] -= 1
                        break

        def sinkhorn_done(e):
            while e[1] > 0:
                e[0] = K.sinkhorn_step(e[0], spec.hc_eps)
                e[1] -= 1
            pending_sinkhorn[:] = [p for p in pending_sinkhorn if p is not e]
            return e[0]

        def sum_streams(t):
            """Sum of per-stream terms in a sublane reduction's order over the N rows."""
            if len(t) == 4:
                return (t[0] + t[2]) + (t[1] + t[3])
            acc = t[0]
            for x_ in t[1:]:
                acc = acc + x_
            return acc

        def mhc_rows(streams, tag, kind):
            """`K.hyper_connection_q` for every row at once on the N stream arrays:
            -> (post [R, N], deferred Sinkhorn entry over comb [R, N, N], block input [R, H])."""
            n, iters, hc_eps = N, spec.hc_sinkhorn_iters, spec.hc_eps
            fn = slab.get(sm, f"hc_{tag}_fn")
            base = slab.getf(smf, kind, f"hc_{tag}_base")
            scale = slab.getf(smf, kind, f"hc_{tag}_scale")
            sf = [x_.astype(F32) for x_ in streams]
            # Each row's streams as one [N * H] row (the per-row norm's bits up to 8 rows).
            flat = K.unweighted_rms_norm(jnp.concatenate(sf, axis=1), eps)
            fnb = fn.astype(BF16)
            hi = flat.astype(BF16)
            r1 = flat - hi.astype(F32)
            mid = r1.astype(BF16)
            lo = (r1 - mid.astype(F32)).astype(BF16)
            coef = sum(
                jax.lax.dot_general(
                    p_, fnb, (((1,), (1,)), ((), ())), preferred_element_type=F32
                )
                for p_ in (hi, mid, lo)
            )
            pre = jax.nn.sigmoid(coef[:, :n] * scale[0, 0] + base[:, :n]) + hc_eps
            post = 2.0 * jax.nn.sigmoid(
                coef[:, n : 2 * n] * scale[0, 1] + base[:, n : 2 * n]
            )
            cw = jnp.stack(
                [
                    coef[:, 2 * n + i * n : 2 * n + (i + 1) * n] * scale[0, 2]
                    + base[:, 2 * n + i * n : 2 * n + (i + 1) * n]
                    for i in range(n)
                ],
                axis=1,
            )
            comb = jax.nn.softmax(cw, axis=-1) + hc_eps
            comb = comb / (jnp.sum(comb, axis=-2, keepdims=True) + hc_eps)
            entry = [comb, iters - 1]
            pending_sinkhorn.append(entry)
            x_in = sum_streams([pre[:, m : m + 1] * sf[m] for m in range(n)])
            return post, entry, x_in.astype(BF16)

        def combine_rows(post, entry, block_out, residual):
            """`K.hyper_combine_vpu` for every row: stream j <- post_j * block_out +
            sum_m comb[m, j] * stream m, rounded to bf16."""
            comb = sinkhorn_done(entry)
            res = [x_.astype(F32) for x_ in residual]
            out = []
            for j in range(N):
                acc = post[:, j : j + 1] * block_out
                for m in range(N):
                    acc = acc + comb[:, m, j : j + 1] * res[m]
                out.append(acc.astype(BF16))
            return tuple(out)

        def rows_to(buf, val):
            """[R, cols] -> buf[b] = rows of request b, zero-padded to the buffer's tile."""
            pad = buf.shape[1] - Q
            for b in range(B):
                blk = val[b * Q : (b + 1) * Q].astype(buf.dtype)
                buf[b] = jnp.pad(blk, ((0, pad), (0, 0)))

        def rows_from(buf):
            """The inverse: [R, cols] from the requests' live rows."""
            return jnp.concatenate([buf[b, pl.ds(0, Q), :] for b in range(B)], axis=0)

        def on_layer(idx, cands, fn):
            """fn(k) for the static or traced layer ordinal `idx`, one of the ascending `cands`:
            a binary walk, log2(n) branches instead of one per layer."""
            if isinstance(idx, int):
                fn(idx)
                return

            def walk(lo, hi):
                if hi - lo == 1:
                    fn(cands[lo])
                    return
                mid = (lo + hi) // 2
                jax.lax.cond(
                    idx < cands[mid], lambda: walk(lo, mid), lambda: walk(mid, hi)
                )

            walk(0, len(cands))

        # KDA checkpoints: slot `qi % 2` of stq / cvq streams straight to the step's pool
        # rows (written in place: the pools are not outputs); a slot is reused only after
        # its transfer is waited.
        def ck_start(slot, k_i, r, cands):
            row = ckrow_ref[r]

            def go(k):
                pltpu.make_async_copy(
                    stq.at[slot], p_tmp[k].at[row], sck.at[slot, 0]
                ).start()
                pltpu.make_async_copy(
                    cvq.at[slot], p_cnv[k].at[row], sck.at[slot, 1]
                ).start()

            on_layer(k_i, cands, go)

        def ck_wait(slot):
            PL.wait_dma(stq.at[slot], sck.at[slot, 0])
            PL.wait_dma(cvq.at[slot], sck.at[slot, 1])

        def kda_prologue(x, k_i, load_states):
            """Gate weights in, `load_states()` started under the qkv projection; the step's
            qkv, f + dt, g and beta rows staged per request. -> (decay, conv w, o_norm)."""
            loads = [
                pltpu.make_async_copy(src, dst, sgrp.at[2 + i])
                for i, (src, dst) in enumerate(
                    [
                        (w_kfg.at[k_i], fgb),
                        (w_kdt.at[k_i], dtv),
                        (w_kconv.at[k_i], cwv),
                        (w_kb.at[k_i], bpv),
                        (w_ka_log.at[k_i], alv),
                        (w_ksc.at[k_i], ksc),
                    ]
                )
            ]
            for c in loads:
                c.start()
            load_states()

            with _scope("kda_qkv"):
                qkv = mv_km(w_kqkv, k_i, H, x, FP8_KDA, warmed=True)
            if FP8_KDA:
                _wait(loads[-1], "ld_wait")
                qkv = qkv * ksc[:, : 3 * qsh]
            warm_km(w_ko, k_i, FP8_KDA)
            for c in loads[:-1] if FP8_KDA else loads:
                _wait(c, "ld_wait")
            f_low = K.matvec_bf16(x, slab.get(sm, "f_a_proj").astype(BF16))
            g_low = K.matvec_bf16(x, slab.get(sm, "g_a_proj").astype(BF16))
            f = K.matvec_bf16(f_low, fgb[:qsh])
            gg_all = K.matvec_bf16(g_low, fgb[qsh:])
            beta_all = jax.nn.sigmoid(K.matvec_bf16(x, bpv[...]))

            rows_to(qkvb, qkv)
            rows_to(fgb2, jnp.concatenate([f + dtv[...], gg_all], axis=1))
            rows_to(btb, beta_all)
            decay = jnp.exp(alv[...]).reshape(hkda, 1)
            cw = cwv[...].astype(F32)
            o_norm = slab.get(sm, "o_norm").reshape(1, dh).astype(F32)
            return decay, cw, o_norm

        def kda_glog(graw, decay):
            lb = spec.linear_lower_bound
            return (
                (lb * jax.nn.sigmoid(decay * graw))
                if lb is not None
                else (
                    -decay
                    * jnp.where(
                        graw > 20.0,
                        graw,
                        jnp.log1p(jnp.exp(jnp.minimum(graw, 20.0))),
                    )
                )
            )

        def kda_out(out, gg, o_norm):
            """Gated RMS norm of one row's heads [hkda, dh] -> [1, qsh]."""
            y = out * jax.lax.rsqrt(
                jnp.mean(jnp.square(out), axis=-1, keepdims=True) + eps
            )
            y = y * o_norm
            return (y * jax.nn.sigmoid(gg)).reshape(1, qsh)

        def kda_o_proj(k_i):
            with _scope("kda_o"):
                return mv_km_allreduce(
                    w_ko,
                    k_i,
                    qsh,
                    rows_from(ysb),
                    FP8_KDA,
                    warmed=True,
                    scale=ksc[:, 3 * qsh :] if FP8_KDA else None,
                )

        def kda(x, k_i, kind, cands):
            """`cands`: the KDA ordinals k_i can take here; the state pools are per layer."""

            def load_state(b):
                row = srow_ref[b]

                def go(k):
                    pltpu.make_async_copy(p_tmp[k].at[row], st, sgrp.at[0]).start()
                    pltpu.make_async_copy(p_cnv[k].at[row], cv3, sgrp.at[1]).start()

                on_layer(k_i, cands, go)

            # The first request's state streams in under the projections.
            decay, cw, o_norm = kda_prologue(x, k_i, lambda: load_state(0))

            n_live = meta_ref[0]

            def per_req(b, carry):
                r0 = pl.multiple_of(b * Q, Q)
                # Padded requests compute as before but write no checkpoints.
                live = b < n_live
                pl.when(b > 0)(lambda: load_state(b))
                PL.wait_dma(st, sgrp.at[0])
                PL.wait_dma(cv3, sgrp.at[1])
                for qi in range(Q):
                    slot, prev = qi % 2, (qi - 1) % 2
                    if qi >= 2:
                        pl.when(live)(lambda slot=slot: ck_wait(slot))
                    else:
                        # Live requests are a prefix: request b - 1 wrote this slot iff it was live.
                        pl.when((b > 0) & (b - 1 < n_live))(
                            lambda slot=slot: ck_wait(slot)
                        )
                    r = r0 + qi
                    x1 = qkvb[b, pl.ds(qi, 1), :].reshape(1, 1, 3 * qsh)
                    conv_out, new_conv = K.conv_step(
                        cv3[...] if qi == 0 else cvq[prev], x1, cw
                    )
                    cvq[slot] = new_conv
                    co = conv_out.reshape(1, 3 * qsh)
                    qv = co[0, :qsh].reshape(hkda, dh)
                    kv_ = co[0, qsh : 2 * qsh].reshape(hkda, dh)
                    vv = co[0, 2 * qsh :].reshape(hkda, dh)

                    graw = fgb2[b, pl.ds(qi, 1), pl.ds(0, qsh)].reshape(hkda, dh)
                    glog = kda_glog(graw, decay)
                    beta = btb[b, pl.ds(qi, 1), :][0]
                    new_state, out = K.kda_step(
                        st[...] if qi == 0 else stq[prev], qv, kv_, vv, glog, beta
                    )
                    stq[slot] = new_state
                    pl.when(live)(lambda slot=slot, r=r: ck_start(slot, k_i, r, cands))

                    gg = fgb2[b, pl.ds(qi, 1), pl.ds(qsh, qsh)].reshape(hkda, dh)
                    ysb[b, pl.ds(qi, 1), :] = kda_out(out, gg, o_norm)
                return carry

            jax.lax.fori_loop(0, B, per_req, 0)
            # The last request's checkpoints, unless the first padded request waited them.
            for slot in range(min(Q, 2)):
                pl.when(B - 1 < n_live)(lambda slot=slot: ck_wait(slot))
            return kda_o_proj(k_i)

        def kda_batched(x, k_i, kind, cands):
            """The KDA phase for KG requests at a time: conv, norms and gates for all rows
            up front, then each query's delta-rule update for the whole group at once."""
            groups = [(g0, min(KG, B - g0)) for g0 in range(0, B, KG)]
            n_live = meta_ref[0]
            k1_ = spec.linear_conv_kernel_dim - 1

            def load_group(g0, n):
                for j in range(n):
                    row = srow_ref[g0 + j]

                    def go(k, j=j, row=row):
                        pltpu.make_async_copy(
                            p_tmp[k].at[row], stB.at[0, j], sgrp.at[0]
                        ).start()
                        pltpu.make_async_copy(
                            p_cnv[k].at[row], cwin.at[j, pl.ds(0, k1_)], sgrp.at[1]
                        ).start()

                    on_layer(k_i, cands, go)

            def ck(src, pools, r, sem):
                """Checkpoint of row r (live requests only) into its pool row."""
                row = ckrow_ref[r]

                def go():
                    on_layer(
                        k_i,
                        cands,
                        lambda k: pltpu.make_async_copy(
                            src, pools[k].at[row], sem
                        ).start(),
                    )

                pl.when(r // Q < n_live)(go)

            def ck_state_wait(par, j, r):
                pl.when(r // Q < n_live)(
                    lambda: PL.wait_dma(stB.at[par, j], sck.at[par, 0])
                )

            decay, cw, o_norm = kda_prologue(x, k_i, lambda: load_group(*groups[0]))
            for gi, (g0, n) in enumerate(groups):
                if gi:
                    load_group(g0, n)
                for j in range(n):
                    PL.wait_dma(stB.at[0, j], sgrp.at[0])
                    PL.wait_dma(cwin.at[j, pl.ds(0, k1_)], sgrp.at[1])
                # Conv windows; every query's conv checkpoint leaves now.
                for j in range(n):
                    b = g0 + j
                    for qi in range(Q):
                        cwin[j, pl.ds(k1_ + qi, 1)] = qkvb[b, pl.ds(qi, 1), :].reshape(
                            1, 1, 3 * qsh
                        )
                    for qi in range(Q):
                        ck(
                            cwin.at[j, pl.ds(qi + 1, k1_)],
                            p_cnv,
                            b * Q + qi,
                            sck.at[0, 1],
                        )
                # Per row: q, k (l2-normed), v, decay, beta; row qi * KG + j.
                for j in range(n):
                    b = g0 + j
                    for qi in range(Q):
                        conv_out, _ = K.conv_step(
                            cwin[j, pl.ds(qi, k1_)], cwin[j, pl.ds(qi + k1_, 1)], cw
                        )
                        co = conv_out.reshape(1, 3 * qsh)
                        t = qi * KG + j
                        kpre[0, t] = K.l2norm(co[0, :qsh].reshape(hkda, dh)) * (
                            dh**-0.5
                        )
                        kpre[1, t] = K.l2norm(co[0, qsh : 2 * qsh].reshape(hkda, dh))
                        kpre[2, t] = co[0, 2 * qsh :].reshape(hkda, dh)
                        graw = fgb2[b, pl.ds(qi, 1), pl.ds(0, qsh)].reshape(hkda, dh)
                        kpre[3, t] = jnp.exp(kda_glog(graw, decay))
                        beta = btb[b, pl.ds(qi, 1), :][0]
                        kpre[4, t] = jnp.broadcast_to(beta[:, None], (hkda, dh))
                for qi in range(Q):
                    src, dst = qi % 2, (qi + 1) % 2
                    if qi >= 2:  # dst holds query qi - 2's checkpoints
                        for j in range(n):
                            ck_state_wait(dst, j, (g0 + j) * Q + qi - 2)
                    t0 = qi * KG
                    S = stB[src, pl.ds(0, n)]
                    qn, kn, vv, dx, bt = (kpre[i, pl.ds(t0, n)] for i in range(5))
                    S = S * dx[..., None]
                    # k as a column, broadcast once for both uses
                    kb = jnp.broadcast_to(kn[..., None], S.shape)
                    kv_mem = jnp.sum(S * kb, axis=-2)
                    delta = (vv - kv_mem) * bt
                    S = S + kb * delta[:, :, None, :]
                    out = jnp.sum(S * qn[..., None], axis=-2)
                    stB[dst, pl.ds(0, n)] = S
                    for j in range(n):
                        b = g0 + j
                        ck(stB.at[dst, j], p_tmp, b * Q + qi, sck.at[dst, 0])
                        gg = fgb2[b, pl.ds(qi, 1), pl.ds(qsh, qsh)].reshape(hkda, dh)
                        ysb[b, pl.ds(qi, 1), :] = kda_out(out[j], gg, o_norm)
                # Outstanding: the last two queries' states, every conv checkpoint.
                for qi in range(max(0, Q - 2), Q):
                    for j in range(n):
                        ck_state_wait((qi + 1) % 2, j, (g0 + j) * Q + qi)
                for j in range(n):
                    for qi in range(Q):
                        pl.when(g0 + j < n_live)(
                            lambda j=j, qi=qi: PL.wait_dma(
                                cwin.at[j, pl.ds(qi + 1, k1_)], sck.at[0, 1]
                            )
                        )
            return kda_o_proj(k_i)

        TK = cfg.attn_tile  # tokens per indexer scan tile
        PT = TK // kp  # pooled records per scan tile
        NT = Lcap // TK
        PR = POOL_ROW
        TKR = PR * kp  # tokens per score row
        NR = Lcap // TKR
        if TK % TKR:
            raise ValueError(f"attn_tile={TK} must be a multiple of {TKR}")
        MR = TK // TKR  # score rows per scan tile
        TPG = TK // ps  # pages per attention tile
        # Split index keys: this chip scores its own OWN pools of every page; its local pool
        # l is global pool (l // OWN) * RPP + me * OWN + l % OWN (pool_owner's offsets).
        OWN = RPP // cfg.index_shards
        TPGL = PT // OWN  # pages per local record tile
        RT = PT // PL.WORD_BYTES  # record word rows per tile; a slot holds scan_tiles
        if IS and (OWN != PL.WORD_BYTES or TPGL % 8 or MR != 1):
            raise ValueError(
                f"split index keys need one word row of pools per page and page, got "
                f"{OWN} pools per page share, {TPGL} pages per tile"
            )

        def glob_pool(lp):
            """Global pool id of this chip's local pool lp."""
            return (lp // OWN) * RPP + me * OWN + lp % OWN

        def n_own_pools(n, chip=None):
            """This chip's (or `chip`'s) local pools among global pools [0, n)."""
            chip = me if chip is None else chip
            full = n // RPP
            return full * OWN + jnp.clip(n - full * RPP - chip * OWN, 0, OWN)

        if Q + kp + 15 > 32:
            raise ValueError(f"n_query={Q}: the pools closed this step span > 32 rows")
        if Q > 16:
            raise ValueError(f"n_query={Q}: a request's new rows are one 16-row block")
        NFP = -(-Q // kp)  # most pools a request closes in one step
        if NFP > 8:
            raise ValueError(f"n_query={Q}: a step closes at most 8 pools per request")
        # A selected-pool entry is (pool << QS | one bit per query); dsa_batch packs a
        # gathered block's two pools into one entry (block << 2Q | bits) when it fits.
        PBK = dsa_batched(cfg) and kp * 2 == BLOCK_ROWS
        PBK = PBK and (Lcap // BLOCK_ROWS) < (1 << (31 - 2 * Q))
        QS, QM = (2 * Q if PBK else Q), (1 << Q) - 1
        if (Lcap // kp) >= 1 << (31 - QS):
            raise ValueError(f"max_len={Lcap}: pool ids overflow {31 - QS} entry bits")
        per = qk + vd
        hmat = PL.hadamard(idh)

        def dot(a, b, dims):
            return jax.lax.dot_general(
                a.astype(BF16), b, (dims, ((), ())), preferred_element_type=F32
            )

        def dsa(x, d_i):
            kvb_cp = pltpu.make_async_copy(w_kvb.at[d_i], kvb, sgrp.at[3])
            kvb_cp.start()
            psc_cp = pltpu.make_async_copy(w_dsc.at[d_i], psc, sem_async.at[7])
            psc_cp.start()

            def page(b, pg):
                return tab_sm[b if TABW else 0, jnp.minimum(pg, PPS - 1)]

            RRP = cfg.raw_ring_pages_cnt

            def raw_page(b, pg):
                if not RRP:
                    return page(b, pg)
                return meta_ref[META_RAW_BASE + b] + pg % RRP

            def rec_fetch(b, t, slot):
                """Tile t's pooled records into rkw[slot]: one DMA when its pages are
                consecutive in the pool, else one per page (same bytes on one semaphore)."""
                pgs = [page(b, t * TPG + i) for i in range(TPG)]
                run = pgs[0] >= 0
                for i in range(1, TPG):
                    run = run & (pgs[i] == pgs[0] + i)
                rows = RPP // PL.WORD_BYTES

                def issue(d):
                    def whole():
                        pltpu.make_async_copy(
                            PL.record_pages(p_rec[d], pgs[0], TPG, RPP, rec_bytes),
                            rkw.at[slot, pl.ds(0, RT)],
                            sgrp.at[6 + slot],
                        ).start()

                    def per_page():
                        for i in range(TPG):
                            pltpu.make_async_copy(
                                PL.record_page(p_rec[d], pgs[i], RPP, rec_bytes),
                                rkw.at[slot, pl.ds(i * rows, rows)],
                                sgrp.at[6 + slot],
                            ).start()

                    pl.when(run)(whole)
                    pl.when(jnp.logical_not(run))(per_page)

                PL.dispatch(d_i, n_dsa, issue)

            def rec_fetch_own(b, t, slot, row0=0):
                """Split index keys: this chip's local record tile t (its OWN pools of each of
                TPGL pages, one word row per page) into rkw[slot] from word row row0: one DMA
                when the tile's pages are consecutive in the pool, else one per page."""

                def issue(d):
                    pgs = [page(b, t * TPGL + i) for i in range(TPGL)]
                    whole = pgs[0] >= 0
                    for i in range(1, TPGL):
                        whole = whole & (pgs[i] == pgs[0] + i)

                    def dma(lo, n):
                        pltpu.make_async_copy(
                            PL.record_pages(p_rec[d], pgs[lo], n, OWN, rec_bytes),
                            rkw.at[slot, pl.ds(row0 + lo, n)],
                            sgrp.at[6 + slot],
                        ).start()

                    pl.when(whole)(lambda: dma(0, TPGL))

                    @pl.when(jnp.logical_not(whole))
                    def _():
                        # A DMA a page: per-chunk run tests cost more than they save.
                        for i in range(TPGL):
                            dma(i, 1)

                PL.dispatch(d_i, n_dsa, issue)

            BT = dsa_batched(cfg)
            RPX = dsa_rp(cfg, tp) and PBK
            RS = cfg.rec_slots
            n_live = meta_ref[0]
            bme = jnp.minimum(me, B - 1)  # the request this chip selects for under RPX
            # Request-parallel only when a live request is past dense_tokens: short ones are
            # cheaper batched (each chip attends its own heads of every request).
            use_rp = jnp.bool_(False)
            for b in range(B):
                use_rp = use_rp | ((b < n_live) & (pos_ref[b] > cfg.dense_tokens))

            def rec_fetch_g(G):
                """Global record tile G of the live requests (request b's first is dsm[b])."""
                b = jnp.int32(0)
                for bb in range(1, B):
                    b = b + (G >= dsm[bb]).astype(jnp.int32)
                rec_fetch(b, G - dsm[b], jax.lax.rem(G, RS))

            if BT:
                # Before the projections: the raw rows around each request's closing pools
                # and the first record tiles do not depend on this step's rows.
                tot = jnp.int32(0)
                for b in range(B):
                    dsm[b] = tot
                    nts_b = (pos_ref[b] + Q - 1) // cfg.attn_tile + 1
                    tot = tot + jnp.where(b < n_live, nts_b, 0)
                dsm[B] = tot

                def raw_issue(d):
                    def one(b, c):
                        p = pos_ref[b]
                        w0 = ((jnp.maximum(p - kp + 1, 0)) // 16) * 16
                        for j in range(2):
                            row0 = w0 + 16 * j
                            pg = raw_page(b, row0 // ps)
                            off = pl.multiple_of(row0 % ps, 16)
                            pltpu.make_async_copy(
                                p_raw[d].at[pg, pl.ds(off, 16)],
                                rawbb.at[b, pl.ds(16 * j, 16)],
                                sgrp.at[0],
                            ).start()
                        return c

                    jax.lax.fori_loop(0, n_live, one, 0)

                PL.dispatch(d_i, n_dsa, raw_issue)

                def ring_g_start():
                    for j in range(RS - 1):
                        pl.when(j < tot)(lambda j=j: rec_fetch_g(jnp.int32(j)))

                if RPX:
                    nts_me = (pos_ref[bme] + Q - 1) // cfg.attn_tile + 1

                    @pl.when(use_rp & (me < n_live))
                    def _():
                        for j in range(RS - 1):
                            pl.when(j < nts_me)(lambda j=j: rec_fetch(bme, j, j))

                    pl.when(jnp.logical_not(use_rp))(ring_g_start)
                else:
                    ring_g_start()

            w_qakv_n, w_qb_n, _ = dsa_scale_widths(spec, tp)
            ql = spec.q_lora_rank
            sc_proj = _scope("dsa_proj")
            sc_proj.__enter__()
            qakv = mv_km(w_qakv, d_i, H, x, True, warmed=True, n_out=w_qakv_n)
            _wait(psc_cp, "ld_wait")
            qakv = qakv * psc[:, :w_qakv_n]
            q_resid = K.rms_norm(
                qakv[:, :ql], slab.get(sm, "q_a_layernorm").reshape(1, -1), eps, BF16
            )
            q_all = mv_km(
                w_qb,
                d_i,
                ql,
                q_resid,
                True,
                n_out=w_qb_n,
                scale=psc[:, w_qakv_n : w_qakv_n + w_qb_n],
            )
            kv_new = K.rms_norm(
                qakv[:, ql:], slab.get(sm, "kv_a_layernorm").reshape(1, -1), eps, BF16
            )
            ik_new = K.layer_norm(
                K.matvec_bf16(x, slab.get(sm, "indexer_wk").astype(BF16)),
                slab.get(sm, "indexer_k_norm_w").reshape(1, -1),
                slab.get(sm, "indexer_k_norm_b").reshape(1, -1),
                1e-6,
            )
            ig_new = K.matvec_bf16(
                x, slab.get(sm, "indexer_compress_gate").astype(BF16)
            )
            with _scope("dsa_indexq"):
                iq_all = mv_km(w_iwq, d_i, spec.q_lora_rank, q_resid)
            hw_all = K.matvec_bf16(
                x, slab.get(sm, "indexer_weights_proj").astype(BF16)
            ) * (hi**-0.5)
            ape = slab.get(sm, "indexer_ape").astype(F32)
            sc_proj.__exit__(None, None, None)

            # The step's rows leave as HBM outputs; this step reads them from the row scratch.
            kv_new = kv_new.astype(BF16)
            raw_new = jnp.concatenate(
                [ik_new.astype(BF16), ig_new.astype(BF16)], axis=1
            )
            sendb[:, pl.ds(0, kvl)] = kv_new
            sendb[:, pl.ds(kvl, 2 * idh)] = raw_new
            cp_nkv = pltpu.make_async_copy(
                sendb.at[:, pl.ds(0, kvl)], o_nkv.at[d_i], sem
            )
            cp_nraw = pltpu.make_async_copy(
                sendb.at[:, pl.ds(kvl, 2 * idh)], o_nraw.at[d_i], sem2
            )
            cp_nkv.start()
            cp_nraw.start()
            cp_nkv.wait()
            cp_nraw.wait()
            ks = ksc_ref[d_i]
            # In fp8 units, rounded as the pool will hold them.
            rows_to(nkvb, (kv_new.astype(F32) * (1.0 / ks)).astype(f8).astype(BF16))
            rows_to(nrawb, raw_new)
            rows_to(qallb, q_all)
            rows_to(hwb, hw_all)
            for r in range(R):
                iqb[pl.ds(r * hi, hi), :] = PL.rotate(iq_all[r].reshape(hi, idh), hmat)
            _wait(kvb_cp, "w_wait")
            nhQ = nh * Q
            if BT:
                # Every request's queries through kv_b at once: rows h * Q + qi of qabsb[b].
                with _scope("dsa_absorb"):
                    qa = [
                        dot(
                            q_all[:, h * qk : (h + 1) * qk],
                            kvb[pl.ds(h * per, qk), :],
                            ((1,), (0,)),
                        )
                        for h in range(nh)
                    ]
                    for b in range(B):
                        blk = jnp.concatenate(
                            [qa[h][b * Q : (b + 1) * Q] for h in range(nh)], axis=0
                        )
                        pad = qabsb.shape[1] - nhQ
                        if pad:
                            blk = jnp.pad(blk, ((0, pad), (0, 0)))
                        qabsb[b] = blk.astype(BF16)
            # Read kv_b per head from the ref: a whole-block f32 value is an 8 MiB spill.
            scaling = qk**-0.5 * ks
            pcol = jax.lax.broadcasted_iota(jnp.int32, (PT, 1), 0)
            lane = jax.lax.broadcasted_iota(jnp.int32, (1, PR), 1)
            CP = cfg.context_parallel
            msk = (
                mskb if CP else scr
            )  # selection masks (in place of the scores when not CP)
            # Context parallel: chip me owns the contiguous score rows [r_lo, r_hi), a
            # multiple of the top-k chunk, so every sweep covers 1/tp of the context.
            RCH = min(
                NR, 64
            )  # top-k chunk; ownership bounds are masked inside the chunk
            own = [
                jnp.int32(0),
                jnp.int32(NR),
            ]  # [r_lo, r_hi), set per request by own_rows_for
            # scr / msk hold rows [base, base + LR): the chunk-aligned start of the share.
            LR = score_rows(NR, tp, cfg)
            base = [jnp.int32(0)]
            # The mask ref compaction and the new rows read, its rows and selection threshold
            # (cp_batch: bscr, selected scores with -inf elsewhere).
            mref = [msk, LR, 0.5]
            # dsa_batch: the last partial top-k chunk in 8-row pieces.
            SUBT = 8 if BT and RCH % 8 == 0 else None

            def own_rows_for(n_rows):
                """CP: chip me owns rows [me * RC, me * RC + RC) of the request's n_rows,
                RC = n_rows / tp rounded up to the 8-row compaction block."""
                if IS:  # every local row is this chip's; n_rows counts local rows
                    own[0], own[1], base[0] = jnp.int32(0), n_rows, jnp.int32(0)
                    return
                if CP:
                    RC = ((n_rows + tp - 1) // tp + 7) // 8 * 8
                    if "bigrc" in MK_ABL:  # ablation: chip 0 owns every row
                        RC = NR
                    own[0] = me * RC
                    own[1] = jnp.minimum(own[0] + RC, n_rows)
                    if "allown" in MK_ABL:  # ablation: every chip owns every row
                        own[0] = jnp.int32(0)
                        own[1] = n_rows
                    base[0] = own[0] // RCH * RCH

            own_row = (
                (lambda r: (r >= own[0]) & (r < own[1])) if CP else (lambda r: True)
            )
            own_rows = (lambda: (own[0], own[1])) if CP else (lambda: None)

            def own_pool(g):
                """Split index keys: whether this chip holds global pool g."""
                return pool_owner(g, RPP, OWN) == me

            def fresh_pool_keys(b, r0, p, last):
                """Rotated keys of the pools this step closes, from the raw rows before `p`
                (two 16-row page reads) and the step's own rows."""
                fp0, fresh = PL.closing_pools(p, Q, kp)
                w0 = ((jnp.maximum(p - kp + 1, 0)) // 16) * 16
                if BT:
                    rawv = rawbb[b]
                else:
                    for j in range(2):
                        row0 = w0 + 16 * j
                        pg, off = raw_page(b, row0 // ps), pl.multiple_of(row0 % ps, 16)
                        PL.dispatch(
                            d_i,
                            n_dsa,
                            lambda d, j=j, pg=pg, off=off: pltpu.make_async_copy(
                                p_raw[d].at[pg, pl.ds(off, 16)],
                                rawb.at[pl.ds(16 * j, 16)],
                                sgrp.at[j],
                            ).start(),
                        )
                    for j in range(2):
                        PL.wait_dma(rawb.at[pl.ds(16 * j, 16)], sgrp.at[j])
                    rawv = rawb[...]
                rr = jax.lax.broadcasted_iota(jnp.int32, (32, 1), 0) + w0
                for qi in range(Q):
                    rawv = jnp.where(rr == p + qi, nrawb[b, pl.ds(qi, 1), :], rawv)
                pk_blk, _ = K.indexer_pool_keys(
                    rawv[:, :idh], rawv[:, idh:], ape, last, kp
                )
                pk_blk = PL.rotate(pk_blk, hmat)
                prow = jax.lax.broadcasted_iota(jnp.int32, (32 // kp, 1), 0) + w0 // kp
                keys = [
                    jnp.sum(
                        jnp.where(prow == fp0 + i, pk_blk, 0.0), axis=0, keepdims=True
                    )
                    for i in range(NFP)
                ]
                pk8 = jnp.concatenate(keys + [jnp.zeros((8 - NFP, idh), F32)], axis=0)
                slot_k = b if cp_batched(cfg) else 0
                stg_npk[slot_k] = pk8
                _dma(stg_npk.at[slot_k], o_npk.at[d_i, b], sem)
                return fp0, fresh, keys

            GS, GR, NG = gather_dims(spec, cfg)
            BR = BLOCK_ROWS
            PPB = BR // kp  # pools per gathered block
            PPP = ps // kp  # pools per page
            TB = min(8, NR)  # score rows compacted per step: one (8, PR) vreg
            if BR % kp or NR % TB:
                raise ValueError(
                    f"kpool {kp} must divide {BR} and {TB} must divide {NR} rows"
                )
            if GS != PR:
                raise ValueError(f"gather_slots must be {PR}, got {GS}")
            sub = jax.lax.broadcasted_iota(jnp.int32, (TB, 1), 0)
            lane8 = jax.lax.broadcasted_iota(jnp.int32, (TB, PR), 1)
            glane = jax.lax.broadcasted_iota(jnp.int32, (1, GR), 1)
            i32 = jnp.int32
            CAND = 16  # selected pools placed per round; a round straddles at most one group
            if PR != 128 or TB > 8:
                raise ValueError("pack_rows needs 128-lane rows, <= 8 per block")

            def pack_rows(sel, val, base):
                """Each row's selected lanes of a [TB, PR] block, packed in lane order and
                rotated to start at lane off % PR, where off = base + the selected count of
                the rows above (row-major slots off .. off + cnt - 1). Returns (values, off,
                cnt, block total in every lane); lanes outside a row's run hold stale values."""
                s32 = sel.astype(i32)
                pre = s32
                for sh in (1, 2, 4, 8, 16, 32, 64):
                    pre = pre + jnp.where(lane8 >= sh, pltpu.roll(pre, sh, 1), 0)
                cnt = jnp.broadcast_to(pre[:, PR - 1 : PR], (TB, PR))
                rp = cnt
                for sh in (1, 2, 4):
                    if sh < TB:
                        rp = rp + jnp.where(sub >= sh, pltpu.roll(rp, sh, 0), 0)
                off = base + rp - cnt
                # Each selected lane moves down by the unselected lanes before it, one shift
                # bit per pass, low bits first: no two lanes ever land on one.
                d = jnp.where(sel, lane8 - (pre - s32), -1)
                v = val
                for sh in (1, 2, 4, 8, 16, 32, 64):
                    ds = pltpu.roll(d, PR - sh, 1)  # lane l holds lane l + sh
                    mv = (ds >= 0) & ((ds & sh) != 0)
                    v = jnp.where(mv, pltpu.roll(v, PR - sh, 1), v)
                    d = jnp.where(mv, ds, jnp.where((d & sh) != 0, -1, d))
                o = off & (PR - 1)
                for sh in (1, 2, 4, 8, 16, 32, 64):
                    v = jnp.where((o & sh) != 0, pltpu.roll(v, sh, 1), v)
                return v, off, cnt, rp[TB - 1 : TB, :]

            def compact(p, nts):
                """Selected pools of every query, in pool order, into gidx (and gsm unless
                split: route() moves them first) as (pool << QS | query bits); returns
                their count."""
                c_tail = p // kp

                def rows(k):
                    return pl.ds(pl.multiple_of(k * TB - base[0], TB), TB)

                def entries(k):
                    """Block k's selected lanes and their entries."""
                    t0 = k * TB
                    qb = jnp.zeros((TB, PR), i32)
                    for q in range(Q):
                        qb = qb | ((mref[0][q, rows(k), :] > mref[2]).astype(i32) << q)
                    pid = (t0 + sub) * PR + lane8
                    if IS:  # entries carry global pool ids; the tail is local only to its holder
                        pid = glob_pool(pid)
                    sel = (qb != 0) & ((t0 + sub) < nts)
                    if spec.index_kpool_always_select_tail:
                        # The open tail pool holds tokens before p that every query attends;
                        # context parallel: only the chip owning p's tile gathers it.
                        tail_own = True if IS else own_row(p // TKR)
                        sel = sel | ((pid == c_tail) & (p % kp > 0) & tail_own)
                    if PBK:
                        # One entry per gathered block (pools 2i, 2i + 1 on even lanes):
                        # (block << 2Q | odd pool's bits << Q | even pool's bits).
                        qb = jnp.where((t0 + sub) < nts, qb, 0)
                        s_i = sel.astype(i32)
                        qb_hi = pltpu.roll(qb, PR - 1, 1)  # lane l holds lane l + 1
                        sel = ((lane8 % PPB) == 0) & (
                            (s_i | pltpu.roll(s_i, PR - 1, 1)) != 0
                        )
                        qb = qb | (qb_hi << Q)
                        pid = pid // PPB
                    return sel, (pid << QS) | qb

                def place(packed, base, cur):
                    """A packed block's gidx rows from row base // GS: (rows, rows complete,
                    first row, the new partial row)."""
                    v, off, cnt, n_blk = packed
                    e = (lane8 - off) & (PR - 1)
                    g0 = base // GS
                    # Rows g0 .. g0 + 8 of gidx: a block holds at most 8 * PR entries.
                    rel = jnp.where(e < cnt, ((off + e) >> 7) - g0, -1)
                    outs = [
                        jnp.max(jnp.where(rel == j, v, 0), axis=0, keepdims=True)
                        for j in range(TB + 1)
                    ]
                    outs[0] = jnp.maximum(cur, outs[0])
                    n_full = (base + n_blk) // GS - g0
                    cur = sum(jnp.where(n_full == j, outs[j], 0) for j in range(TB + 1))
                    return outs, n_full, g0, cur

                def store(outs, n_full, g0):
                    for j in range(TB):

                        @pl.when(j < n_full)
                        def _(j=j):
                            gidx[pl.ds(g0 + j, 1), :] = outs[j]

                NB = 4  # blocks per step: independent chains; the roll latency overlaps

                def steps(n, k0):
                    """A loop step of n blocks from k0 + n * kn as independent chains, each
                    offset by the totals before it (vectors); stores after all of them (no
                    branch between)."""

                    def step(kn, carry):
                        # cur: gidx row base // GS so far, zeros past base.
                        cur, base = carry
                        packed, b_vec = [], base
                        for i in range(n):
                            sel, val = entries(k0 + n * kn + i)
                            v, off, cnt, tot = pack_rows(sel, val, b_vec)
                            packed.append((v, off, cnt, tot))
                            b_vec = b_vec + tot
                        placed = []
                        for v, off, cnt, tot in packed:
                            n_blk = jnp.max(tot)
                            outs, full, g0, cur = place((v, off, cnt, n_blk), base, cur)
                            placed.append((outs, full, g0))
                            base = base + n_blk
                        for outs, full, g0 in placed:
                            store(outs, full, g0)
                        return cur, base

                    return step

                zrow = jnp.zeros((1, GS), i32)
                k_lo = own[0] // TB
                k_hi = jnp.maximum(
                    k_lo, jnp.minimum((nts + TB - 1) // TB, (own[1] + TB - 1) // TB)
                )
                # Whole NB-block steps, then the remaining blocks one at a time.
                n_nb = (k_hi - k_lo) // NB
                carry = jax.lax.fori_loop(
                    0, n_nb, steps(NB, k_lo), (zrow, jnp.int32(0))
                )
                k_1 = k_lo + NB * n_nb
                cur, n_sel = jax.lax.fori_loop(0, k_hi - k_1, steps(1, k_1), carry)
                gidx[pl.ds(n_sel // GS, 1), :] = cur
                # Split index keys: the selection is already this chip's own.
                if MS == 1 or IS:
                    to_smem()
                return n_sel

            def to_smem():
                cp = pltpu.make_async_copy(gidx, gsm, gsem.at[0])
                cp.start()
                cp.wait()

            def route(n_sel):
                """Split latent cache: exchange every chip's selected pools and keep, in
                order, those at this chip's offsets in gidx / gsm; returns their count.
                The chips' lists are disjoint (row ranges), so the kept entries
                partition the request's selection by owner."""
                cpglsrc[pl.ds(0, NG), :] = gidx[...]
                cpglsrc[pl.ds(NG, 1), :] = jnp.full((1, GS), n_sel, i32)
                par = cp_exchange(lambda d: cpglsrc, cpgl, 3)

                def take(d, row_g, n_d, carry):
                    cur, nxt, base_, g = carry
                    row = cpgl[par, d, pl.ds(row_g, 1), :]
                    own = pool_owner(row >> QS, PPP, SUB // kp)
                    mine = ((row_g * GS + lane) < n_d) & (own == me)
                    s32 = mine.astype(i32)
                    pre = s32
                    for sh in (1, 2, 4, 8, 16, 32, 64):
                        pre = pre + jnp.where(lane >= sh, pltpu.roll(pre, sh, 1), 0)
                    rank = pre - s32
                    n_row = jnp.sum(s32)

                    def more(st):
                        return st[2] < n_row

                    def place(st):
                        cur, nxt, done, base_, g = st
                        for j in range(CAND):
                            v = jnp.sum(jnp.where(mine & (rank == done + j), row, 0))
                            s_rel = base_ + done + j - g * GS
                            cur = jnp.where(lane == s_rel, v, cur)
                            nxt = jnp.where(lane == s_rel - GS, v, nxt)
                        done = jnp.minimum(done + CAND, n_row)
                        full = base_ + done >= (g + 1) * GS

                        @pl.when(full)
                        def _():
                            gidx[pl.ds(g, 1), :] = cur

                        cur = jnp.where(full, nxt, cur)
                        nxt = jnp.where(full, jnp.zeros_like(nxt), nxt)
                        g = jnp.where(full, g + 1, g)
                        return cur, nxt, done, base_, g

                    cur, nxt, _, base_, g = jax.lax.while_loop(
                        more, place, (cur, nxt, jnp.int32(0), base_, g)
                    )
                    return cur, nxt, base_ + n_row, g

                zrow = jnp.zeros((1, GS), i32)
                carry = (zrow, zrow, jnp.int32(0), jnp.int32(0))
                for d in range(tp):
                    n_d = jnp.max(cpgl[par, d, pl.ds(NG, 1), :])
                    carry = jax.lax.fori_loop(
                        0,
                        (n_d + GS - 1) // GS,
                        lambda row_g, c, d=d, n_d=n_d: take(d, row_g, n_d, c),
                        carry,
                    )
                cur, _, n_own, g = carry
                gidx[pl.ds(g, 1), :] = cur
                to_smem()
                return n_own

            UNSEL = -1e30  # exact in bf16, so the exchange carries it unchanged

            def put_scores(dst, n_rows, m_ref=None, s_ref=None, thr=0.5):
                """Every query's selected scores into dst's rows 0 .. Q - 1 ([1, hsh] each).
                Split index keys with at most hsh / PR local rows: the masked rows
                themselves (the cut reads the scores as a multiset, so no compaction).
                A pool is selected where m_ref > thr."""
                m_ref = msk if m_ref is None else m_ref
                s_ref = scr if s_ref is None else s_ref

                def compacted():
                    for q, row in enumerate(compact_scores(n_rows, m_ref, s_ref, thr)):
                        dst[pl.ds(q, 1), :] = row

                if not IS:
                    compacted()
                    return
                NGRP = hsh // PR

                def direct():
                    for q in range(Q):
                        dst[pl.ds(q, 1), :] = jnp.concatenate(
                            [
                                jnp.where(
                                    (m_ref[q, pl.ds(r, 1), :] > thr) & (r < n_rows),
                                    s_ref[q, pl.ds(r, 1), :],
                                    UNSEL,
                                )
                                for r in range(NGRP)
                            ],
                            axis=1,
                        )

                pl.when(n_rows <= NGRP)(direct)
                pl.when(n_rows > NGRP)(compacted)

            def compact_scores(n_rows, m_ref, s_ref, thr):
                """Each query's selected scores (own rows), in pool order, as one [1, hsh]
                row; unfilled lanes hold UNSEL (scores are finite and far above it). The
                queries run as independent chains in one block loop."""
                NGRP = hsh // PR  # 128-lane groups in the row
                if hsh % PR or selk > hsh:
                    raise ValueError(
                        f"H/tp={hsh} must hold {selk} scores in 128-lane groups"
                    )

                def rows(k):
                    return pl.ds(pl.multiple_of(k * TB - base[0], TB), TB)

                def merge(grp, packed):
                    """Fold a packed block into the query's output groups."""
                    v, off, cnt = packed
                    # Row r's run now starts at lane off % PR; its slots are off + e.
                    e = (lane8 - off) & (PR - 1)
                    slot = jnp.where(e < cnt, off + e, -1)
                    return tuple(
                        jnp.maximum(
                            grp[gg],
                            jnp.max(
                                jnp.where((slot >> 7) == gg, v, UNSEL),
                                axis=0,
                                keepdims=True,
                            ),
                        )
                        for gg in range(NGRP)
                    )

                def blocks(n, k0):
                    """A loop step of n blocks from k0 + n * kn for every query: n * Q
                    independent chains."""

                    def step(kn, carry):
                        out = []
                        for q, (grp, b_q) in enumerate(carry):
                            for i in range(n):
                                k = k0 + n * kn + i
                                sel = (m_ref[q, rows(k), :] > thr) & (
                                    (k * TB + sub) < n_rows
                                )
                                v, off, cnt, tot = pack_rows(
                                    sel, s_ref[q, rows(k), :], b_q
                                )
                                grp = merge(grp, (v, off, cnt))
                                b_q = b_q + tot
                            out.append((grp, b_q))
                        return tuple(out)

                    return step

                init = tuple(jnp.full((1, PR), UNSEL, F32) for _ in range(NGRP))
                k_lo = own[0] // TB
                k_hi = jnp.maximum(
                    k_lo, jnp.minimum((n_rows + TB - 1) // TB, (own[1] + TB - 1) // TB)
                )
                zero = jnp.zeros((1, PR), i32)  # slots filled so far, in every lane
                # Block pairs, then the last block alone when the count is odd.
                n_2 = (k_hi - k_lo) // 2
                res = jax.lax.fori_loop(0, n_2, blocks(2, k_lo), ((init, zero),) * Q)
                k_1 = k_lo + 2 * n_2
                res = jax.lax.fori_loop(0, k_hi - k_1, blocks(1, k_1), res)
                return [jnp.concatenate(list(grp), axis=1) for grp, _ in res]

            def merge_topk(b, p, n_rows):
                """Context parallel: exchange every chip's selected scores, find the global
                top-k threshold per query, and rewrite this chip's mask to its share."""
                put_scores(cpscsrc, n_rows)
                par = cp_exchange(lambda d: cpscsrc, cpsc, 1)
                # [Q, H]: query q's row holds chip c's selected scores at lanes c*hsh. All
                # queries bisect together; a query whose count is reached stops moving.
                g = jnp.concatenate(
                    [
                        jnp.concatenate(
                            [cpsc[par, d, pl.ds(q, 1), :] for d in range(tp)], axis=1
                        )
                        for q in range(Q)
                    ],
                    axis=0,
                )
                lo, hi_, quota = global_cut(g)
                los = [lo[q] for q in range(Q)]
                his = [hi_[q] for q in range(Q)]
                needs = [quota[q] for q in range(Q)]

                def stack(vs):
                    return jnp.stack([jnp.reshape(v, (1, 1)) for v in vs], axis=0)

                K.topk_write(
                    scr,
                    msk,
                    lo=stack(los),
                    hi=stack(his),
                    need=stack(needs),
                    n_tiles=n_rows,
                    chunk_tiles=RCH,
                    rows=own_rows(),
                    within=True,
                    base=base[0],
                )

            def global_cut(g):
                """[R, tp * hsh] every chip's selected scores (chip c at lanes c * hsh) -> per
                row (lo, hi, quota) [R, 1]: this chip keeps s > hi and its first quota ties."""
                lane_h = jax.lax.broadcasted_iota(jnp.int32, (1, H), 1)
                valid = g > 0.5 * UNSEL
                want = jnp.minimum(
                    jnp.sum(valid.astype(i32), axis=1, keepdims=True), selk
                )
                lo0 = jnp.min(jnp.where(valid, g, jnp.inf), axis=1, keepdims=True) - 1.0
                hi0 = jnp.max(g, axis=1, keepdims=True) + 1.0

                def cnt(t):
                    return jnp.sum((g > t).astype(i32), axis=1, keepdims=True)

                def more(st):
                    i, lo, hi_, c_lo, c_hi = st
                    return (i < 40) & (jnp.max((c_lo != want).astype(i32)) > 0)

                def step_(st):
                    i, lo, hi_, c_lo, c_hi = st
                    mid = 0.5 * (lo + hi_)
                    c = cnt(mid)
                    go = c_lo != want
                    up = go & (c >= want)
                    down = go & (c < want)
                    return (
                        i + 1,
                        jnp.where(up, mid, lo),
                        jnp.where(down, mid, hi_),
                        jnp.where(up, c, c_lo),
                        jnp.where(down, c, c_hi),
                    )

                _, lo, hi_, c_lo, c_hi = jax.lax.while_loop(
                    more, step_, (jnp.int32(0), lo0, hi0, cnt(lo0), cnt(hi0))
                )
                exact = c_lo == want
                hi_ = jnp.where(exact, lo, hi_)
                need = jnp.where(exact, 0, want - c_hi)
                tie = (g > lo) & ~(g > hi_)
                chip = lane_h // hsh
                before = jnp.sum((tie & (chip < me)).astype(i32), axis=1, keepdims=True)
                mine = jnp.sum((tie & (chip == me)).astype(i32), axis=1, keepdims=True)
                quota = jnp.clip(need - before, 0, mine)
                return lo, hi_, quota

            def gather_group(b, g, slot, n_sel):
                """DMA the group's selected pools (8-row blocks) into kvw[slot], entries past
                n_sel not fetched. A split cache holds the pool's block at its row in this
                chip's share."""

                n_here = jnp.minimum(n_sel - g * GS, GS)
                UN = 4  # entries per loop step: independent address chains overlap

                def issue(d):
                    def one(s):
                        pid = gsm[g, s] >> QS
                        pg = page(b, pid // PPP)
                        off = pl.multiple_of(pool_block_row(pid, kp, ps, SUB, BR), BR)
                        pltpu.make_async_copy(
                            PL.nope_page(p_nope[d], pg, SUB).at[pl.ds(off, BR)],
                            kvw.at[slot, pl.ds(pl.multiple_of(s * BR, BR), BR)],
                            sgrp.at[4 + slot],
                        ).start()

                    def quad(i, c):
                        for j in range(UN):
                            one(i * UN + j)
                        return c

                    def tail(s, c):
                        one(s)
                        return c

                    n_q = n_here // UN
                    jax.lax.fori_loop(0, n_q, quad, 0)
                    jax.lax.fori_loop(n_q * UN, n_here, tail, 0)

                PL.dispatch(d_i, n_dsa, issue)

            def index_q(b, r0):
                """Request b's indexer queries [Q * hi, idh] and head weights for scoring."""
                iq_cat = iqb[pl.ds(pl.multiple_of(r0 * hi, hi), Q * hi), :]
                hw_q = hwb[b, pl.ds(0, Q), :]
                if Q == 1:
                    return iq_cat, hw_q
                hcol = jax.lax.broadcasted_iota(jnp.int32, (Q, Q * hi), 1)
                hrow = jax.lax.broadcasted_iota(jnp.int32, (Q, Q * hi), 0)
                hw_blk = jnp.where(hcol // hi == hrow, jnp.tile(hw_q, (1, Q)), 0.0)
                return iq_cat, hw_blk.astype(F32)

            def select(b, r0, p, last, fp0, fresh, keys):
                """Top-k pool mask of each query into `scr`, scoring the pooled records."""
                nts = last // TK + 1
                iq_cat, hw_blk = index_q(b, r0)
                # Context parallel: this chip scans the tiles of its row range; j indexes them.
                if CP and MR != 1:
                    raise ValueError("context_parallel needs attn_tile == kpool * 128")
                t_of = (lambda j: own[0] + j) if CP else (lambda j: j)
                n_scan = (
                    jnp.maximum(0, jnp.minimum(nts, own[1]) - own[0]) if CP else nts
                )
                fetch = rec_fetch_own if IS else rec_fetch
                if not BT:
                    for j in range(RS - 1):
                        pl.when(j < n_scan)(lambda j=j: fetch(b, t_of(j), j))
                g0 = dsm[b] if BT else None

                def score_tile(j, c):
                    t = t_of(j)
                    if BT:
                        # Batched: one ring over the live requests' tiles (the next request's
                        # first tiles land while this one selects and attends); rp: this
                        # chip's request alone.
                        G = g0 + j
                        g_ring = jnp.logical_not(use_rp) if RPX else True
                        slot = jax.lax.rem(jnp.where(g_ring, G, j) if RPX else G, RS)
                        PL.wait_dma(rkw.at[slot, pl.ds(0, RT)], sgrp.at[6 + slot])
                        pl.when(g_ring & (G + RS - 1 < dsm[B]))(
                            lambda: rec_fetch_g(G + RS - 1)
                        )
                        if RPX:
                            pl.when(use_rp & (j + RS - 1 < n_scan))(
                                lambda: rec_fetch(
                                    b, j + RS - 1, jax.lax.rem(j + RS - 1, RS)
                                )
                            )
                    else:
                        slot = jax.lax.rem(j, RS)
                        PL.wait_dma(rkw.at[slot, pl.ds(0, RT)], sgrp.at[6 + slot])

                        @pl.when(j + RS - 1 < n_scan)
                        def _():
                            fetch(b, t_of(j + RS - 1), jax.lax.rem(j + RS - 1, RS))

                    pk = PL.unpack_records(rkw[slot, pl.ds(0, RT)], idh)
                    for i in range(NFP):
                        lp = pcol + t * PT
                        # Split index keys: the closing pool's local row, if this chip's.
                        hit = (glob_pool(lp) if IS else lp) == fp0 + i
                        pk = jnp.where(hit & (i < fresh), keys[i], pk)
                    sc = K.indexer_scores(iq_cat, hw_blk, pk, idh**-0.5)
                    r0 = pl.multiple_of(t * MR, MR) if MR > 1 else t - base[0]
                    scr[:, pl.ds(r0, MR), :] = sc.reshape(Q, MR, PR)
                    return c

                with _scope("dsa_scores"):
                    jax.lax.fori_loop(0, n_scan, score_tile, 0)
                # Chunked over the score scratch: whole-context values spill ~30 MiB at 1M.
                # Split index keys: the local rows (rows past them hold stale masks).
                n_rows = own[1] if IS else last // TKR + 1
                sc_topk = _scope("dsa_topk")
                sc_topk.__enter__()
                lo, hi_, need = K.topk_bisect(
                    scr,
                    k=selk,
                    p=p,
                    kp=kp,
                    n_tiles=n_rows,
                    chunk_tiles=RCH,
                    rows=own_rows(),
                    base=base[0],
                    sub_tiles=SUBT,
                    pool_of=glob_pool if IS else None,
                )
                K.topk_write(
                    scr,
                    msk,
                    lo=lo,
                    hi=hi_,
                    need=need,
                    n_tiles=n_rows,
                    chunk_tiles=RCH,
                    rows=own_rows(),
                    base=base[0],
                    sub_tiles=SUBT,
                )
                sc_topk.__exit__(None, None, None)
                if CP and "notopk" not in MK_ABL:
                    with _scope("dsa_merge_topk"):
                        merge_topk(b, p, n_rows)

            def new_hit(qi, i, p):
                """Whether query qi selected the pool of the step's new row i (local mask)."""
                ti, ci = (p + i) // TKR, ((p + i) % TKR) // kp
                owner = own_row(ti)  # the mask row is current only on its owner
                if IS:
                    gp = (p + i) // kp
                    lp = (gp // RPP) * OWN + gp % OWN
                    ti, ci, owner = lp // PR, lp % PR, own_pool(gp)
                row = mref[0][qi, pl.ds(jnp.clip(ti - base[0], 0, mref[1] - 1), 1), :]
                hit = jnp.where((lane == ci) & (row > mref[2]), 1.0, 0.0)
                return (jnp.sum(hit) > 0.5) & owner

            def allowed_new(p, tok_ids):
                """[Q, 16] f32 0/1 mask of each query over the step's own new rows."""
                rows = []
                for qi in range(Q):
                    p_q = p + qi
                    sel = jnp.zeros(tok_ids.shape, jnp.bool_)
                    for i in range(Q):
                        sel = sel | ((tok_ids == p + i) & new_hit(qi, i, p))
                    if spec.index_kpool_always_select_tail:
                        tail_count = jax.lax.rem(p_q + 1, kp)
                        tail_lo = p_q + 1 - tail_count
                        sel = sel | ((tok_ids >= tail_lo) & (tail_count > 0))
                    # Each new row once: on its pool's holder, or its tile's owner.
                    mine = own_pool(tok_ids // kp) if IS else own_row(tok_ids // TKR)
                    sel = sel & (tok_ids <= p_q) & mine
                    rows.append(jnp.where(sel, 1.0, 0.0).astype(F32))
                return jnp.concatenate(rows, axis=0) if Q > 1 else rows[0]

            def allowed_group(p, g, n_sel):
                """[Q, GR] f32 0/1 mask over group g's gathered rows: a row counts for query
                q when its pool was selected by q (or is q's open tail) and it is before p."""
                v = gidx[pl.ds(g, 1), :]
                pid = jnp.repeat(v >> QS, BR, axis=1)
                qb = jnp.repeat(v & QM, BR, axis=1)
                i_r = glane % BR
                tok = (pid // PPB) * BR + i_r
                in_pool = (i_r // kp) == (pid % PPB)
                valid = (g * GS + glane // BR) < n_sel
                rows = []
                for qi in range(Q):
                    p_q = p + qi
                    sel = ((qb >> qi) & 1) > 0
                    if spec.index_kpool_always_select_tail:
                        tail_count = jax.lax.rem(p_q + 1, kp)
                        tail_lo = p_q + 1 - tail_count
                        sel = sel | ((tok >= tail_lo) & (tail_count > 0))
                    sel = sel & in_pool & valid & (tok < p)
                    rows.append(jnp.where(sel, 1.0, 0.0).astype(F32))
                return jnp.concatenate(rows, axis=0) if Q > 1 else rows[0]

            nha = tp * nh if CP else nh  # heads attended per chip: all of them under CP
            nhQ = nh * Q

            def heads(mask_rows, n=None):
                """[Q, width] 0/1 -> bool [n * Q, width] in the (head, query) row order."""
                return jnp.tile(mask_rows, (nha if n is None else n, 1)) > 0.5

            def q_absorbed(b):
                """Request b's queries through kv_b: [nh * Q, kvl] rows h * Q + qi."""
                qrows = qallb[b, pl.ds(0, Q), :]
                return jnp.concatenate(
                    [
                        dot(
                            qrows[:, h * qk : (h + 1) * qk],
                            kvb[pl.ds(h * per, qk), :],
                            ((1,), (0,)),
                        )
                        for h in range(nh)
                    ],
                    axis=0,
                )

            qpar = [0]

            def share_queries(b):
                """CP: every chip's absorbed queries for request b (per-request exchange)."""
                cpqsrc[...] = q_absorbed(b).astype(BF16)
                rowi = jax.lax.broadcasted_iota(jnp.int32, cpqsrc.shape, 0) // 8
                if "patq" in MK_ABL:  # debug: stamp me * 10 + 100 * layer + row / 8
                    cpqsrc[...] = (me * 10 + 100 * d_i + rowi).astype(F32).astype(BF16)
                if (
                    "patqs" in MK_ABL
                ):  # debug: small identical-per-block stamp (no overflow)
                    cpqsrc[...] = ((me * 10 + rowi).astype(F32) * 0.001).astype(BF16)
                qpar[0] = cp_exchange(lambda d: cpqsrc, cpq, 0)
                return qpar[0]

            def online_step(q_bf, carry, kvt_b, allowed):
                m_o, l_o, a_o = carry
                lg = dot(q_bf, kvt_b, ((1,), (1,))) * scaling
                lg = jnp.where(allowed, lg, -jnp.inf)
                m_n = jnp.maximum(m_o, jnp.max(lg, axis=1, keepdims=True))
                shift = jnp.where(jnp.isfinite(m_n), m_n, 0.0)
                pr = jnp.where(allowed, jnp.exp(lg - shift), 0.0)
                alpha = jnp.exp(m_o - shift)
                l_n = alpha * l_o + jnp.sum(pr, axis=1, keepdims=True)
                a_n = alpha * a_o + dot(pr, kvt_b, ((1,), (0,)))
                return m_n, l_n, a_n

            def attend_init(n=None):
                rows = (nha if n is None else n) * Q
                return (
                    jnp.full((rows, 1), -jnp.inf, F32),
                    jnp.zeros((rows, 1), F32),
                    jnp.zeros((rows, kvl), F32),
                )

            def attend_new_rows(b, p, q_bf, carry, n=None, out=None):
                """The step's own rows (one 16-row block; a one-row MXU operand does not lower);
                dsa_batch: the request's latents -> out (latb[b])."""
                new_tok = p + jax.lax.broadcasted_iota(jnp.int32, (1, 16), 1)
                allowed = allowed_new(p, new_tok)  # under CP: the rows in own tiles
                m_f, l_f, a_f = online_step(q_bf, carry, nkvb[b], heads(allowed, n))
                if BT:
                    lat = a_f / (l_f + 1e-30)
                    if out is None:
                        latb[b, pl.ds(0, nhQ), :] = lat
                    else:
                        out[...] = lat
                return m_f, l_f, a_f

            def attend(b, r0, p, n_sel):
                """Online softmax over the request's selected pools, then its own new rows."""
                part = attend_partials(b, r0, p, n_sel)
                if BT:
                    return
                m_f, l_f, a_f = part
                if CP:
                    with _scope("dsa_merge_attn"):
                        l_f, a_f = merge_attn(b, m_f, l_f, a_f, n_sel)
                attend_out(b, l_f, a_f)

            def attend_partials(b, r0, p, n_sel):
                """Request b's (m, l, acc) over this chip's selected pools and new rows."""
                n_groups = (n_sel + GS - 1) // GS
                if CP:
                    with _scope("dsa_share_q"):
                        qpar_b = share_queries(b)
                    # Rows d * nhQ + h * Q + qi: chip d's heads, from this request's exchange.
                    q_bf = jnp.concatenate([cpq[qpar_b, d] for d in range(tp)], axis=0)
                elif BT:
                    q_bf = qabsb[b, pl.ds(0, nhQ), :]
                else:
                    q_bf = q_absorbed(b).astype(BF16)  # rows h * Q + qi

                pl.when(n_groups > 0)(lambda: gather_group(b, 0, 0, n_sel))
                rowi = jax.lax.broadcasted_iota(jnp.int32, (GR, 1), 0)

                def step(carry, kvt_b, allowed):
                    return online_step(q_bf, carry, kvt_b, allowed)

                def attend_group(g, carry):
                    slot = jax.lax.rem(g, 2)
                    n_here = jnp.minimum(n_sel - g * GS, GS)
                    # Byte-counted waits for n_here blocks, in power-of-two pieces.
                    for k in range(GS.bit_length()):
                        n = 1 << k
                        pl.when((n_here & n) != 0)(
                            lambda n=n: PL.wait_dma(
                                kvw.at[slot, pl.ds(0, n * BR)], sgrp.at[4 + slot]
                            )
                        )

                    @pl.when(g + 1 < n_groups)
                    def _():
                        gather_group(b, g + 1, 1 - slot, n_sel)

                    # Rows past the fetched blocks are stale VMEM: zero words are 0.0 in fp8.
                    words = jnp.where(rowi < n_here * BR, kvw[slot], jnp.uint32(0))
                    kvt_b = PL.unpack_nope(words)
                    return step(carry, kvt_b, heads(allowed_group(p, g, n_sel)))

                with _scope("dsa_attend"):
                    carry = jax.lax.fori_loop(0, n_groups, attend_group, attend_init())
                return attend_new_rows(b, p, q_bf, carry)

            def attend_out(b, l_f, a_f):
                """Request b's attention rows of this chip's heads (through kv_b) into attb."""
                outs = []
                for h in range(nh):
                    lat = a_f[h * Q : (h + 1) * Q] / (l_f[h * Q : (h + 1) * Q] + 1e-30)
                    w_vc = kvb[pl.ds(h * per + qk, vd), :]
                    outs.append(dot(lat, w_vc, ((1,), (1,))) * ks)
                out = jnp.concatenate(outs, axis=1).astype(BF16)
                attb[b] = jnp.pad(out, ((0, 16 - Q), (0, 0)))
                if (
                    "dumpatt" in MK_ABL
                ):  # debug: request 0's attention rows -> its new-KV rows

                    @pl.when(b == 0)
                    def _():
                        o_nkv[d_i, pl.ds(0, Q), pl.ds(0, kvl)] = out[:, :kvl]

            GPG = GR // ps  # pages per gather group
            MRG = GR // TKR  # score rows per gather group
            if BT and (GR % ps or GR % TKR or MS != 1):
                raise ValueError(
                    f"dense DSA needs whole pages and score rows per {GR}-row group"
                )
            # Pool lane l -> its kp token lanes: the dense mask's expansion (exact 0/1 matmul).
            expand = (
                jax.lax.broadcasted_iota(jnp.int32, (PR, TKR), 1) // kp
                == jax.lax.broadcasted_iota(jnp.int32, (PR, TKR), 0)
            ).astype(BF16)

            def gather_dense(b, g, slot, n_pg):
                """Pages [g * GPG, n_pg) of the group into kvw[slot]: one DMA when all GPG are
                consecutive in the pool, else one per page."""
                n_here = jnp.minimum(n_pg - g * GPG, GPG)
                pgs = [page(b, g * GPG + i) for i in range(GPG)]
                run = n_here == GPG
                for i in range(1, GPG):
                    run = run & (pgs[i] == pgs[0] + i)

                def issue(d):
                    def whole():
                        pltpu.make_async_copy(
                            PL.nope_pages(p_nope[d], pgs[0], GPG, ps),
                            kvw.at[slot],
                            sgrp.at[4 + slot],
                        ).start()

                    def per_page():
                        for i in range(GPG):
                            pl.when(i < n_here)(
                                lambda i=i: pltpu.make_async_copy(
                                    PL.nope_page(p_nope[d], pgs[i], ps),
                                    kvw.at[slot, pl.ds(i * ps, ps)],
                                    sgrp.at[4 + slot],
                                ).start()
                            )

                    pl.when(run)(whole)
                    pl.when(jnp.logical_not(run))(per_page)

                PL.dispatch(d_i, n_dsa, issue)

            def allowed_dense(p, g):
                """[Q, GR] f32 0/1 over the group's tokens: selected by q (pool mask expanded
                to tokens) or q's open tail, and before p."""
                mm = jnp.concatenate(
                    [
                        msk[qi, pl.ds(g * MRG + r, 1), :]
                        for r in range(MRG)
                        for qi in range(Q)
                    ],
                    axis=0,
                )  # [MRG * Q, PR], row r * Q + qi
                ex = jnp.dot(mm.astype(BF16), expand, preferred_element_type=F32)
                selm = jnp.concatenate(
                    [ex[r * Q : (r + 1) * Q] for r in range(MRG)], axis=1
                )  # [Q, GR]
                tok = g * GR + glane
                rows = []
                for qi in range(Q):
                    p_q = p + qi
                    sel = selm[qi : qi + 1] > 0.5
                    if spec.index_kpool_always_select_tail:
                        tail_count = jax.lax.rem(p_q + 1, kp)
                        tail_lo = p_q + 1 - tail_count
                        sel = sel | ((tok >= tail_lo) & (tail_count > 0))
                    sel = sel & (tok < p)
                    rows.append(jnp.where(sel, 1.0, 0.0).astype(F32))
                return jnp.concatenate(rows, axis=0) if Q > 1 else rows[0]

            def attend_dense(b, p, q_bf=None, n=None, out=None):
                """Short context: every cached page under the pool mask (no compaction);
                q_bf / n / out: another chip's heads too (dsa_rp)."""
                n_pg = (p + ps - 1) // ps
                n_groups = (n_pg + GPG - 1) // GPG
                if q_bf is None:
                    q_bf = qabsb[b, pl.ds(0, nhQ), :]
                rowi = jax.lax.broadcasted_iota(jnp.int32, (GR, 1), 0)
                pl.when(n_groups > 0)(lambda: gather_dense(b, 0, 0, n_pg))

                def group(g, carry):
                    slot = jax.lax.rem(g, 2)
                    n_here = jnp.minimum(n_pg - g * GPG, GPG)

                    def wait_page(i, c):
                        PL.wait_dma(kvw.at[slot, pl.ds(0, ps)], sgrp.at[4 + slot])
                        return c

                    jax.lax.fori_loop(0, n_here, wait_page, 0)

                    @pl.when(g + 1 < n_groups)
                    def _():
                        gather_dense(b, g + 1, 1 - slot, n_pg)

                    # Rows past the fetched pages are stale VMEM: zero words are 0.0 in fp8.
                    words = jnp.where(rowi < n_here * ps, kvw[slot], jnp.uint32(0))
                    kvt_b = PL.unpack_nope(words)
                    return online_step(
                        q_bf, carry, kvt_b, heads(allowed_dense(p, g), n)
                    )

                with _scope("dsa_attend_dense"):
                    carry = jax.lax.fori_loop(0, n_groups, group, attend_init(n))
                attend_new_rows(b, p, q_bf, carry, n, out)

            BPP = ps // BR  # gathered blocks per page
            MAXR = 16  # blocks per run DMA: pieces of 16, 8, 4, 2, 1

            def gather_blocks(b, g, slot, n_sel):
                """Group g's selected blocks into kvw[slot] (block s at rows 8s): one DMA per run
                of blocks consecutive in the pool, entries past n_sel not fetched."""
                n_here = jnp.minimum(n_sel - g * GS, GS)

                def issue(d):
                    src = PL.nope_rows(p_nope[d])

                    def flush(r_src, r_dst, r_len):
                        off = jnp.int32(0)
                        for k in reversed(range(MAXR.bit_length())):
                            n = 1 << k
                            hit = (r_len & n) != 0

                            @pl.when(hit)
                            def _(n=n, off=off):
                                a = pl.multiple_of(r_src + off * BR, BR)
                                o = pl.multiple_of(r_dst + off * BR, BR)
                                pltpu.make_async_copy(
                                    src.at[pl.ds(a, n * BR)],
                                    kvw.at[slot, pl.ds(o, n * BR)],
                                    sgrp.at[4 + slot],
                                ).start()

                            off = off + jnp.where(hit, n, 0)

                    def one(s, st):
                        r_src, r_dst, r_len = st
                        blk = gsm[g, s] >> QS
                        a = page(b, blk // BPP) * ps + (blk % BPP) * BR
                        cont = (r_len > 0) & (r_len < MAXR) & (a == r_src + r_len * BR)

                        @pl.when(jnp.logical_not(cont) & (r_len > 0))
                        def _():
                            flush(r_src, r_dst, r_len)

                        return (
                            jnp.where(cont, r_src, a),
                            jnp.where(cont, r_dst, s * BR),
                            jnp.where(cont, r_len + 1, 1),
                        )

                    z = jnp.int32(0)
                    r_src, r_dst, r_len = jax.lax.fori_loop(0, n_here, one, (z, z, z))
                    pl.when(r_len > 0)(lambda: flush(r_src, r_dst, r_len))

                PL.dispatch(d_i, n_dsa, issue)

            def wait_blocks(slot, n_here):
                """Byte-counted wait for n_here blocks, in power-of-two pieces."""
                for k in range(GS.bit_length()):
                    n = 1 << k
                    pl.when((n_here & n) != 0)(
                        lambda n=n: PL.wait_dma(
                            kvw.at[slot, pl.ds(0, n * BR)], sgrp.at[4 + slot]
                        )
                    )

            def allowed_blocks(p, g, n_sel):
                """[Q, GR] f32 0/1 over group g's gathered rows (block entries): a row counts for
                query q when q selected its pool (or it is q's open tail) and it is before p."""
                v = gidx[pl.ds(g, 1), :]
                blk = jnp.repeat(v >> QS, BR, axis=1)
                bits = jnp.repeat(v & ((1 << QS) - 1), BR, axis=1)
                i_r = glane % BR
                tok = blk * BR + i_r
                qb = (bits >> (Q * (i_r // kp))) & QM
                valid = (g * GS + glane // BR) < n_sel
                rows = []
                for qi in range(Q):
                    p_q = p + qi
                    sel = ((qb >> qi) & 1) > 0
                    if spec.index_kpool_always_select_tail:
                        tail_count = jax.lax.rem(p_q + 1, kp)
                        tail_lo = p_q + 1 - tail_count
                        sel = sel | ((tok >= tail_lo) & (tail_count > 0))
                    sel = sel & valid & (tok < p)
                    rows.append(jnp.where(sel, 1.0, 0.0).astype(F32))
                return jnp.concatenate(rows, axis=0) if Q > 1 else rows[0]

            def attend_blocks(b, p, n_sel, q_bf=None, n=None, out=None):
                """Long context: online softmax over the selected blocks, then the new rows."""
                n_groups = (n_sel + GS - 1) // GS
                if q_bf is None:
                    q_bf = qabsb[b, pl.ds(0, nhQ), :]
                rowi = jax.lax.broadcasted_iota(jnp.int32, (GR, 1), 0)
                pl.when(n_groups > 0)(lambda: gather_blocks(b, 0, 0, n_sel))

                def group(g, carry):
                    slot = jax.lax.rem(g, 2)
                    n_here = jnp.minimum(n_sel - g * GS, GS)
                    wait_blocks(slot, n_here)

                    @pl.when(g + 1 < n_groups)
                    def _():
                        gather_blocks(b, g + 1, 1 - slot, n_sel)

                    words = jnp.where(rowi < n_here * BR, kvw[slot], jnp.uint32(0))
                    kvt_b = PL.unpack_nope(words)
                    return online_step(
                        q_bf, carry, kvt_b, heads(allowed_blocks(p, g, n_sel), n)
                    )

                with _scope("dsa_attend"):
                    carry = jax.lax.fori_loop(0, n_groups, group, attend_init(n))
                attend_new_rows(b, p, q_bf, carry, n, out)

            def per_req_batched(b, carry):
                r0 = pl.multiple_of(b * Q, Q)
                p = pos_ref[b]
                last = p + Q - 1
                with _scope("dsa_keys"):
                    fp0, fresh, keys = fresh_pool_keys(b, r0, p, last)
                select(b, r0, p, last, fp0, fresh, keys)
                dense = p <= cfg.dense_tokens
                pl.when(dense)(lambda: attend_dense(b, p))

                @pl.when(jnp.logical_not(dense))
                def _():
                    with _scope("dsa_compact"):
                        n_sel = compact(p, last // TKR + 1)
                    if PBK:
                        attend_blocks(b, p, n_sel)
                    else:
                        attend(b, r0, p, n_sel)

                return carry

            def run_rp():
                """Chip r scores, selects and attends request r with every chip's heads: its
                queries arrive in one exchange, its latents go back to their heads' chips in
                another. Returns the latents' parity."""

                # Every chip writes every request's closing pools back.
                def keys_all(b, c):
                    p = pos_ref[b]
                    fresh_pool_keys(b, pl.multiple_of(b * Q, Q), p, p + Q - 1)
                    return c

                # The queries travel while this chip scores and selects.
                par_q, xq = cp_exchange_start(lambda d: qabsb.at[min(d, B - 1)], qx, 0)
                with _scope("dsa_keys"):
                    jax.lax.fori_loop(0, n_live, keys_all, 0)
                n_all = tp * nh
                # The selected-block count (tile offsets unused here).
                N_SEL = dsm.shape[0] - 1

                @pl.when(me < n_live)
                def _():
                    b = bme
                    p = pos_ref[b]
                    last = p + Q - 1
                    r0 = pl.multiple_of(b * Q, Q)
                    fp0, fresh, keys = fresh_pool_keys(b, r0, p, last)
                    select(b, r0, p, last, fp0, fresh, keys)

                    @pl.when(p > cfg.dense_tokens)
                    def _():
                        with _scope("dsa_compact"):
                            dsm[N_SEL] = compact(p, last // TKR + 1)

                with _scope("dsa_xq"):
                    cp_exchange_wait(xq)

                @pl.when(me < n_live)
                def _():
                    b = bme
                    p = pos_ref[b]
                    last = p + Q - 1
                    # Rows s * nhQ + h * Q + qi: chip s's heads.
                    q_bf = jnp.concatenate(
                        [qx[par_q, s, pl.ds(0, nhQ), :] for s in range(tp)], axis=0
                    )
                    out = lstg.at[pl.ds(0, n_all * Q)]
                    dense = p <= cfg.dense_tokens
                    pl.when(dense)(lambda: attend_dense(b, p, q_bf, n_all, out))

                    @pl.when(jnp.logical_not(dense))
                    def _():
                        attend_blocks(b, p, dsm[N_SEL], q_bf, n_all, out)

                with _scope("dsa_xl"):
                    return cp_exchange(lambda d: lstg.at[pl.ds(d * nhQ, nhQ)], lx, 1)

            def att_lanes():
                rr = jax.lax.broadcasted_iota(jnp.int32, (nhQ, PR), 0)
                ll = jax.lax.broadcasted_iota(jnp.int32, (nhQ, PR), 1)
                return rr, ll

            def att_src(d):
                """Staged partials for chip d's heads."""
                return cpsrc.at[:, pl.ds(d * kvl, kvl)]

            def stage_partials(m_f, l_f, a_f):
                """Each head owner's (acc, m, l) partials over this chip's share into cpsrc."""
                rr, ll = att_lanes()
                zpad = jnp.zeros((1, kvl - PR), F32)

                def as_row(col):  # [nhQ, 1] -> [1, kvl], value i at lane i
                    r = jnp.sum(jnp.where(ll == rr, col, 0.0), axis=0, keepdims=True)
                    return jnp.concatenate([r, zpad], axis=1)

                zrows = jnp.zeros((6, kvl), F32)
                for c in range(tp):
                    rows = slice(c * nhQ, (c + 1) * nhQ)
                    cols = pl.ds(c * kvl, kvl)
                    cpsrc[pl.ds(0, nhQ), cols] = a_f[rows]
                    # m and l as one full 8-row tile store (rows nhQ, nhQ + 1, then zeros).
                    cpsrc[pl.ds(nhQ, 8), cols] = jnp.concatenate(
                        [as_row(m_f[rows]), as_row(l_f[rows]), zrows], axis=0
                    )

            def merge_partials(par):
                """The eight chips' partials of own heads from cpatt[par] -> (den, num)."""
                rr, ll = att_lanes()

                def as_col(row):  # [1, PR] lanes -> [nhQ, 1]
                    return jnp.sum(
                        jnp.where(ll == rr, jnp.broadcast_to(row, (nhQ, PR)), 0.0),
                        axis=1,
                        keepdims=True,
                    )

                ms = [
                    as_col(cpatt[par, d, pl.ds(nhQ, 1), pl.ds(0, PR)])
                    for d in range(tp)
                ]
                ls = [
                    as_col(cpatt[par, d, pl.ds(nhQ + 1, 1), pl.ds(0, PR)])
                    for d in range(tp)
                ]
                M = ms[0]
                for d in range(1, tp):
                    M = jnp.maximum(M, ms[d])
                shift = jnp.where(jnp.isfinite(M), M, 0.0)
                den = jnp.zeros((nhQ, 1), F32)
                num = jnp.zeros((nhQ, kvl), F32)
                for d in range(tp):
                    w = jnp.exp(ms[d] - shift)
                    den = den + w * ls[d]
                    num = num + w * cpatt[par, d, pl.ds(0, nhQ), :]
                return den, num

            def merge_attn(b, m_f, l_f, a_f, n_sel=None):
                """Context parallel: send each head owner its (acc, m, l) partials over this
                chip's context share; merge the eight partials of own heads here -> (den, num)."""
                AR = cp_att_rows(nh, Q)
                stage_partials(m_f, l_f, a_f)
                if (
                    "noxchg" in MK_ABL
                ):  # ablation: own heads' rows, no exchange (exact only
                    # when this chip owns the whole context, e.g. with the bigrc knob)
                    pick = [jnp.where(me == c, 1.0, 0.0) for c in range(tp)]
                    den = sum(l_f[c * nhQ : (c + 1) * nhQ] * pick[c] for c in range(tp))
                    num = sum(a_f[c * nhQ : (c + 1) * nhQ] * pick[c] for c in range(tp))
                    return den, num
                if (
                    "chksel" in MK_ABL
                ):  # debug: carry n_sel in row nhQ + 2, lane 0 of every block
                    for c in range(tp):
                        cpsrc[pl.ds(nhQ + 2, 1), pl.ds(c * kvl, kvl)] = jnp.full(
                            (1, kvl), 1.0, F32
                        ) * n_sel.astype(F32)
                if (
                    "patxall" in MK_ABL
                ):  # debug: stamp every row of block c: me*10 + c + row/8
                    rowa = jax.lax.broadcasted_iota(jnp.int32, (AR, kvl), 0) // 8
                    for c in range(tp):
                        cpsrc[:, pl.ds(c * kvl, kvl)] = (me * 10 + c + rowa).astype(F32)
                if "patx" in MK_ABL:  # debug: stamp block c's m row with me * 10 + c
                    for c in range(tp):
                        cpsrc[pl.ds(nhQ, 8), pl.ds(c * kvl, kvl)] = jnp.full(
                            (8, kvl), 1.0, F32
                        ) * (me * 10 + c + 100 * d_i).astype(F32)  # + layer
                par = cp_exchange(att_src, cpatt, 2)
                if (
                    "dumpx" in MK_ABL
                ):  # debug: received m rows of request 0 -> its new-KV rows

                    @pl.when(b == 0)
                    def _():
                        for d in range(tp):
                            o_nkv[d_i, pl.ds(d // 2, 1), pl.ds((d % 2) * PR, PR)] = (
                                cpatt[par, d, pl.ds(nhQ, 1), pl.ds(0, PR)].astype(BF16)
                            )

                if (
                    "chksel" in MK_ABL
                ):  # debug: n_sel and l[row 0] per slot as 3-bit digits
                    # (fp8 on the pool path holds only integers <= 16 exactly): lanes
                    # 4d..4d+3 = n_sel digits, 32+4d.. = l digits, 64+4d.. = l row 1.
                    lane_ = jax.lax.broadcasted_iota(jnp.int32, (1, PR), 1)
                    out = jnp.zeros((1, PR), F32)

                    def digits(v, base):
                        iv = v.astype(jnp.int32)
                        o = out
                        for k in range(4):
                            dig = ((iv >> (9 - 3 * k)) & 7).astype(F32)
                            o = jnp.where(lane_ == base + k, dig, o)
                        return o

                    for d in range(tp):
                        ns = jnp.sum(
                            jnp.where(
                                lane_ == 0,
                                cpatt[par, d, pl.ds(nhQ + 2, 1), pl.ds(0, PR)],
                                0.0,
                            )
                        )
                        l0 = jnp.sum(
                            jnp.where(
                                lane_ == 0,
                                cpatt[par, d, pl.ds(nhQ + 1, 1), pl.ds(0, PR)],
                                0.0,
                            )
                        )
                        l1 = jnp.sum(
                            jnp.where(
                                lane_ == 1,
                                cpatt[par, d, pl.ds(nhQ + 1, 1), pl.ds(0, PR)],
                                0.0,
                            )
                        )
                        out = digits(ns, 4 * d)
                        out = digits(l0, 32 + 4 * d)
                        out = digits(l1, 64 + 4 * d)

                    @pl.when(b == 0)
                    def _():
                        o_nkv[d_i, pl.ds(0, 1), pl.ds(0, PR)] = out.astype(BF16)

                if (
                    "chkxall" in MK_ABL
                ):  # debug: per-slot max |slot d - stamp(d, me)| -> row 0
                    lane_ = jax.lax.broadcasted_iota(jnp.int32, (1, PR), 1)
                    rowa = jax.lax.broadcasted_iota(jnp.int32, (AR, kvl), 0) // 8
                    out = jnp.zeros((1, PR), F32)
                    for d in range(tp):
                        exp_ = (d * 10 + me + rowa).astype(F32)
                        out = jnp.where(
                            lane_ == d, jnp.max(jnp.abs(cpatt[par, d] - exp_)), out
                        )

                    @pl.when(b == 0)
                    def _():
                        o_nkv[d_i, pl.ds(0, 1), pl.ds(0, PR)] = out.astype(BF16)

                if (
                    "chkatt" in MK_ABL
                ):  # debug: per-slot max |slot d - own slot| -> new-KV row 0
                    lane_ = jax.lax.broadcasted_iota(jnp.int32, (1, PR), 1)
                    out = jnp.zeros((1, PR), F32)
                    mine = [jnp.where(me == c, 1.0, 0.0) for c in range(tp)]
                    own_acc = sum(
                        cpatt[par, c, pl.ds(0, nhQ), :] * mine[c] for c in range(tp)
                    )
                    own_ml = sum(
                        cpatt[par, c, pl.ds(nhQ, 2), :] * mine[c] for c in range(tp)
                    )
                    for d in range(tp):
                        da = jnp.max(jnp.abs(cpatt[par, d, pl.ds(0, nhQ), :] - own_acc))
                        ml = jnp.abs(cpatt[par, d, pl.ds(nhQ, 2), :] - own_ml)
                        ml = jnp.where(jnp.isfinite(ml), ml, 0.0)
                        out = jnp.where(lane_ == d, da, out)
                        out = jnp.where(lane_ == 8 + d, jnp.max(ml[0:1]), out)
                        out = jnp.where(lane_ == 16 + d, jnp.max(ml[1:2]), out)

                    @pl.when(b == 0)
                    def _():
                        o_nkv[d_i, pl.ds(0, 1), pl.ds(0, PR)] = out.astype(BF16)

                if (
                    "dumpq" in MK_ABL
                ):  # debug: received query slots (row 0) -> new-KV rows

                    @pl.when(b == 0)
                    def _():
                        for d in range(tp):
                            o_nkv[d_i, pl.ds(d // 2, 1), pl.ds((d % 2) * PR, PR)] = cpq[
                                qpar[0], d, pl.ds(0, 1), pl.ds(0, PR)
                            ]

                return merge_partials(par)

            def per_req(b, carry):
                r0 = pl.multiple_of(b * Q, Q)
                # Stage this request's page table from HBM into SMEM (O(1) SMEM in B).
                if not TABW:
                    _dma(tab_ref.at[b], tab_sm.at[pl.ds(0, 1)], sem)
                p = pos_ref[b]
                last = p + Q - 1
                n_rows = last // TKR + 1
                # Split index keys: this chip's local rows of the pools up to last's.
                own_rows_for(
                    (n_own_pools(last // kp + 1) + PR - 1) // PR if IS else n_rows
                )
                fp0, fresh, keys = fresh_pool_keys(b, r0, p, last)
                select(b, r0, p, last, fp0, fresh, keys)
                with _scope("dsa_compact"):
                    n_sel = compact(p, own[1] if IS else n_rows)
                if MS > 1 and not IS:
                    with _scope("dsa_route"):
                        n_sel = route(n_sel)
                attend(b, r0, p, n_sel)
                return carry

            CB = cp_batched(cfg)
            RB, CBR = cb_dims(spec, layout, cfg)
            # Chunk rows: an [RB, CBT, PR] f32 chunk is ~32 vregs, in 8-row tiles dividing CBR.
            CBT = max(
                [c for c in range(8, CBR + 1, 8) if CBR % c == 0 and c <= 256 // RB]
                or [8]
            )
            if CB and (CBR % CBT or CBR % TB or CBR > LR):
                raise ValueError(f"cp_batch_rows {CBR}: not whole {CBT}-row chunks")
            SG = scan_tiles(cfg)
            if CB and CBR % SG:
                raise ValueError(f"cp_batch_rows {CBR}: not whole {SG}-tile groups")

            def cb_rows(b, chip=None):
                """Split index keys: request b's score rows here (or on `chip`)."""
                n = (pos_ref[b] + Q - 1) // kp + 1
                return (n_own_pools(n, chip) + PR - 1) // PR

            def cb_request(G):
                """The live request of global scan group G (request b's first is dsm[b])."""
                b = jnp.int32(0)
                for bb in range(1, B):
                    b = b + (G >= dsm[bb]).astype(jnp.int32)
                return b

            def cb_select():
                """cp_batch: every live request's local top-k at once, then the global cut of
                all of them from one exchange of their selected scores: bscr keeps the
                selected pools' scores, -inf elsewhere."""
                # The ring walks groups of SG local tiles; request b's first group is dsm[b].
                tot, n_max = jnp.int32(0), jnp.int32(0)
                for b in range(B):
                    dsm[b] = tot
                    nb = jnp.where(b < n_live, cb_rows(b), 0)
                    tot, n_max = tot + (nb + SG - 1) // SG, jnp.maximum(n_max, nb)
                dsm[B] = tot

                def n_tiles_g(G, b):
                    """Tiles of request b's group G - dsm[b] that hold its records."""
                    return jnp.minimum(cb_rows(b) - (G - dsm[b]) * SG, SG)

                def fetch_g(G):
                    b = cb_request(G)
                    t0, slot = (G - dsm[b]) * SG, jax.lax.rem(G, RS)

                    # One tile's DMA code in a loop, not SG unrolled copies (smaller code).
                    def tile(j, c):
                        rec_fetch_own(b, t0 + j, slot, row0=j * RT)
                        return c

                    jax.lax.fori_loop(0, n_tiles_g(G, b), tile, 0)

                # Records of the first tiles stream in while the closing pools' keys form.
                for j in range(RS - 1):
                    pl.when(j < tot)(lambda j=j: fetch_g(jnp.int32(j)))

                def keys_b(b, c):
                    p = pos_ref[b]
                    fresh_pool_keys(b, pl.multiple_of(b * Q, Q), p, p + Q - 1)
                    return c

                with _scope("dsa_keys"):
                    jax.lax.fori_loop(0, n_live, keys_b, 0)
                pcol_g = jax.lax.broadcasted_iota(jnp.int32, (SG * PT, 1), 0)

                def score_g(G, c):
                    b = cb_request(G)
                    t0 = (G - dsm[b]) * SG
                    n_t, slot = n_tiles_g(G, b), jax.lax.rem(G, RS)
                    with _scope("dsa_sc_wait"):
                        for j in range(SG):  # byte-counted: one tile's bytes per wait
                            pl.when(j < n_t)(
                                lambda: PL.wait_dma(
                                    rkw.at[slot, pl.ds(0, RT)], sgrp.at[6 + slot]
                                )
                            )
                    with _scope("dsa_sc_fetch"):
                        pl.when(G + RS - 1 < tot)(lambda: fetch_g(G + RS - 1))

                    def score(n):
                        """Scores of the slot's first n tiles into request b's rows."""
                        pk = PL.unpack_records(rkw[slot, pl.ds(0, n * RT)], idh)
                        col = pcol_g[: n * PT]
                        if n > 1:  # tiles past the request's last hold stale VMEM
                            pk = jnp.where(col < n_t * PT, pk, 0.0)
                        fp0, fresh = PL.closing_pools(pos_ref[b], Q, kp)
                        gp = glob_pool(col + t0 * PT)
                        for i in range(NFP):
                            key = stg_npk[b, pl.ds(i, 1), :]
                            pk = jnp.where((gp == fp0 + i) & (i < fresh), key, pk)
                        iq_cat, hw_blk = index_q(b, pl.multiple_of(b * Q, Q))
                        sc = K.indexer_scores(iq_cat, hw_blk, pk, idh**-0.5)
                        for j in range(n):
                            bscr[pl.ds(b * Q, Q), pl.ds(t0 + j, 1), :] = sc[
                                :, j * PR : (j + 1) * PR
                            ].reshape(Q, 1, PR)

                    if SG == 1:
                        score(1)
                    else:  # a one-tile group (short request) scores one tile only
                        pl.when(n_t == 1)(lambda: score(1))
                        pl.when(n_t > 1)(lambda: score(SG))
                    return c

                with _scope("dsa_scores"):
                    jax.lax.fori_loop(0, tot, score_g, 0)
                row = jax.lax.broadcasted_iota(jnp.int32, (RB, 1, 1), 0)
                qpos, lim = row % Q, jnp.zeros((RB, 1, 1), jnp.int32)
                for b in range(B):
                    on = row // Q == b
                    qpos = qpos + jnp.where(on, pos_ref[b], 0)
                    lim = jnp.where(on & (b < n_live), cb_rows(b), lim)
                with _scope("dsa_topk"):
                    lo, hi_, need = K.topk_bisect(
                        bscr,
                        k=selk,
                        p=0,
                        kp=kp,
                        n_tiles=n_max,
                        chunk_tiles=CBT,
                        pool_of=glob_pool,
                        qpos=qpos,
                        limit=lim,
                    )
                    K.topk_write(
                        bscr,
                        bscr,
                        lo=lo,
                        hi=hi_,
                        need=need,
                        n_tiles=n_max,
                        chunk_tiles=CBT,
                        keep=True,
                    )
                with _scope("dsa_merge_topk"):
                    bsrc[...] = jnp.full(bsrc.shape, UNSEL, F32)

                    def scores_b(b, c):
                        own_rows_for(cb_rows(b))
                        r0 = b * Q
                        put_scores(
                            bsrc.at[pl.ds(r0, Q)],
                            own[1],
                            bscr.at[pl.ds(r0, Q)],
                            bscr.at[pl.ds(r0, Q)],
                            -jnp.inf,
                        )
                        return c

                    with _scope("dsa_mt_pack"):
                        jax.lax.fori_loop(0, n_live, scores_b, 0)
                    with _scope("dsa_mt_xchg"):
                        par = cp_exchange(lambda d: bsrc, bx, 4)
                    with _scope("dsa_mt_cut"):
                        g = jnp.concatenate([bx[par, d] for d in range(tp)], axis=1)
                        lo, hi_, quota = global_cut(g)
                    with _scope("dsa_mt_write"):
                        K.topk_write(
                            bscr,
                            bscr,
                            lo=lo.reshape(RB, 1, 1),
                            hi=hi_.reshape(RB, 1, 1),
                            need=quota.reshape(RB, 1, 1),
                            n_tiles=n_max,
                            chunk_tiles=CBT,
                            keep=True,
                        )

            def cb_attend_overlap(b, carry):
                """cp_batch: request b's selection from bscr and its attention, with request
                b - 1's partials in flight meanwhile (merged after b's attention)."""
                r0 = pl.multiple_of(b * Q, Q)
                p = pos_ref[b]
                own_rows_for(cb_rows(b))
                mref[:] = [bscr.at[pl.ds(r0, Q)], CBR, -jnp.inf]
                with _scope("dsa_compact"):
                    n_sel = compact(p, own[1])
                m_f, l_f, a_f = attend_partials(b, r0, p, n_sel)
                mref[:] = [msk, LR, 0.5]
                pl.when(b > 0)(lambda: cb_merge_prev(b - 1))
                stage_partials(m_f, l_f, a_f)
                cp_exchange_start(att_src, cpatt, 2)
                return carry

            def cb_merge_prev(b):
                """Wait the last partials round (request b's), merge, write b's rows."""
                with _scope("dsa_merge_attn"):
                    par = jax.lax.rem(cpctr[2] - 1, cpatt.shape[0])
                    cp_exchange_wait(cp_exchange_copies(att_src, cpatt, 2, par))
                    den, num = merge_partials(par)
                attend_out(b, den, num)

            def cb_all():
                cb_select()
                jax.lax.fori_loop(0, n_live, cb_attend_overlap, 0)
                cb_merge_prev(n_live - 1)
                for b in range(1, B):
                    # Rows of requests past the live count stay finite.
                    @pl.when(b >= n_live)
                    def _(b=b):
                        attb[b] = jnp.zeros(attb.shape[1:], attb.dtype)

            if BT:
                # Waits every live request's raw rows (one semaphore, byte-counted).
                def wait_raw(b, c):
                    PL.wait_dma(rawbb.at[0], sgrp.at[0])
                    return c

                jax.lax.fori_loop(0, n_live, wait_raw, 0)

                def batched():
                    jax.lax.fori_loop(0, n_live, per_req_batched, 0)
                    for b in range(1, B):
                        # Rows of requests past the live count stay finite.
                        @pl.when(b >= n_live)
                        def _(b=b):
                            latb[b] = jnp.zeros(latb.shape[1:], F32)

                if RPX:

                    @pl.when(use_rp)
                    def _():
                        par_l = run_rp()
                        for b in range(B):  # request b's latents, from b's chip
                            v = lx[par_l, b]
                            latb[b] = jnp.where(b < n_live, v, 0.0) if b else v

                    pl.when(jnp.logical_not(use_rp))(batched)
                else:
                    batched()

                def lat_of(b, h):
                    return latb[b, pl.ds(h * Q, Q), :]

                with _scope("dsa_out"):
                    outs = []
                    for h in range(nh):
                        lat_h = jnp.concatenate(
                            [lat_of(b, h) for b in range(B)], axis=0
                        )
                        w_vc = kvb[pl.ds(h * per + qk, vd), :]
                        outs.append(dot(lat_h, w_vc, ((1,), (1,))) * ks)
                    att_rows = jnp.concatenate(outs, axis=1).astype(BF16)
            elif CB:
                # Batched while every live request's rows on chip 0 (the most) fit the
                # batched refs: one path on all chips, as the paths' exchanges differ.
                fits = jnp.bool_(True)
                for b in range(B):
                    fits = fits & ((b >= n_live) | (cb_rows(b, 0) <= CBR))
                pl.when(fits)(cb_all)

                @pl.when(jnp.logical_not(fits))
                def _():
                    jax.lax.fori_loop(0, B, per_req, 0)

                att_rows = rows_from(attb)
            else:
                jax.lax.fori_loop(0, B, per_req, 0)
                att_rows = rows_from(attb)
            with _scope("dsa_o"):
                o_off = w_qakv_n + w_qb_n
                return mv_km_allreduce(
                    w_do,
                    d_i,
                    nh * vd,
                    att_rows,
                    True,
                    scale=psc[:, o_off : o_off + H],
                )

        def moe_early(m_i):
            """Start the router and scale fetches before the FFN-side mHC."""
            router = w_router.at[m_i]
            if cfg.split_router:
                router = router.at[pl.ds(0, nexp // 2)]
            fetch = [(router, rtr)]
            if not CH_EXPERTS:
                fetch += [
                    (w_egus.at[m_i], egs),
                    (w_edns.at[m_i], eds),
                    (w_sgus.at[m_i], s_sgu),
                    (w_sdns.at[m_i], s_sdn),
                ]
            early = [
                pltpu.make_async_copy(src, dst, sem_async.at[i])
                for i, (src, dst) in enumerate(fetch)
            ]
            for c in early:
                c.start()
            for c in shared_copies(m_i):
                c.start()
            return early

        def expert_copies(sl, gu, dn, gu_s=None, dn_s=None, part=slice(None)):
            """`part` picks the descriptors to build; an unused descriptor warns at trace."""
            if CH_EXPERTS:
                makers = [
                    lambda: pltpu.make_async_copy(gu, r8a.at[sl], s8a.at[sl]),
                    lambda: pltpu.make_async_copy(dn, r8d.at[sl], s8d.at[sl]),
                    lambda: pltpu.make_async_copy(gu_s, egsr.at[sl], s8s.at[0, sl]),
                    lambda: pltpu.make_async_copy(dn_s, edsr.at[sl], s8s.at[1, sl]),
                ]
                return [mk() for mk in makers[part]]
            return [
                pltpu.make_async_copy(
                    gu, r8a.at[sl, pl.ds(0, 2 * moesh), pl.ds(0, H)], s8a.at[sl]
                ),
                pltpu.make_async_copy(
                    dn, r8d.at[sl, pl.ds(0, H), pl.ds(0, moesh)], s8d.at[sl]
                ),
            ]

        def shared_copies(m_i):
            if CH_EXPERTS:
                return expert_copies(
                    0,
                    w_sgu.at[m_i],
                    w_sdn.at[m_i],
                    w_sgus.at[pl.ds(m_i, 1)],
                    w_sdns.at[pl.ds(m_i, 1)],
                )
            return expert_copies(0, w_sgu.at[m_i], w_sdn.at[m_i])

        def moe(x, m_i, kind, early, m_cands):
            """`m_cands`: the MoE ordinals m_i can take here; the expert refs are per layer."""
            with _scope("router_wait"):
                _wait(early[0], "e_wait")
            route_kw = dict(
                top_k=kexp,
                norm_topk_prob=spec.norm_topk_prob,
                routed_scaling_factor=spec.routed_scaling_factor,
            )
            sc_route = _scope("moe_route")
            sc_route.__enter__()
            gate, logits = rtr[...], None
            if cfg.split_router:
                # Expert logits are independent columns: two halves give the same bits.
                half = nexp // 2
                lg0 = K.matvec_bf16(x, gate)
                cp = pltpu.make_async_copy(
                    w_router.at[m_i, pl.ds(half, half)], rtr, sem_async.at[0]
                )
                cp.start()
                _wait(cp, "e_wait")
                logits = jnp.concatenate([lg0, K.matvec_bf16(x, rtr[...])], axis=1)
            bias = slab.getf(smf, kind, "router_bias")
            if R == 1 and kexp == 8:
                mask, wts, idxs = K.route_experts_ids(
                    x, gate, bias, logits=logits, **route_kw
                )
            else:
                mask, wts = K.route_experts(x, gate, bias, logits=logits, **route_kw)
                idxs = None
            # The union of the rows' experts: at most every expert once.
            n_slot = min(kexp * R, nexp)
            union = (
                mask
                if R == 1
                else jnp.max(mask.astype(jnp.int32), axis=0, keepdims=True) > 0
            )
            # R > 1: the union ids go to SMEM once (padded with the sentinel), so a traced
            # entry's id is a scalar read, not a vector reduce and move per expert DMA.
            guard = R > 1
            ids_cp = None
            if guard:
                MSEL = msel.shape[1]
                full = K.mask_to_indices_mxu(union, MSEL)
                idxs = full[:n_slot] if idxs is None else idxs
                msel[...] = jnp.broadcast_to(full.reshape(1, MSEL), (8, MSEL))
                ids_cp = pltpu.make_async_copy(msel, msel_s, msem.at[0])
                ids_cp.start()
            elif idxs is None:
                idxs = K.mask_to_indices_mxu(union, n_slot)
            base = m_i * nexp
            acc = jnp.zeros((R, H), F32)
            # Unused union slots hold sentinel nexp: clamp it for the fetch; its weight is zero.
            safe = jnp.minimum(idxs, nexp - 1)
            sc_route.__exit__(None, None, None)

            # Entry 0 is the shared expert, whose copy moe_early already started;
            # entry k >= 1 is union slot k - 1.
            n_e = 1 + n_slot
            # R > 1: union ids are ascending with unused slots last, so only the first n_u run.
            n_u = jnp.sum(union.astype(jnp.int32)) if guard else None

            def entry_ids(e):
                """(routed id, fetch id) of union slot e; e may be traced (read from SMEM)."""
                if isinstance(e, int):
                    return idxs[e], safe[e]
                i = msel_s[0, e]
                return i, jnp.minimum(i, nexp - 1)

            def is_shared(k):
                return isinstance(k, int) and k == 0

            def slot_copies(k, m=None, part=slice(None)):
                """Entry k's copies from layer m's experts; any layer for a wait (same shapes)."""
                if is_shared(k):
                    return shared_copies(m_i)
                m = m_cands[0] if m is None else m
                _, s = entry_ids(k - 1)
                return expert_copies(
                    k % S,
                    w_egu[m].at[s],
                    w_edn[m].at[s],
                    w_egus.at[pl.ds(base + s, 1)],
                    w_edns.at[pl.ds(base + s, 1)],
                    part=part,
                )

            def when(k, fn):
                if not guard or is_shared(k):
                    fn()
                else:
                    pl.when(k - 1 < n_u)(fn)

            def start(k):
                def go():
                    if is_shared(k) or len(m_cands) == 1:
                        for c in slot_copies(k):
                            c.start()
                        return

                    # Binary search over the layer's refs: log2(n) branches per expert, not n.
                    def walk(lo, hi):
                        if hi - lo == 1:
                            for c in slot_copies(k, m_cands[lo], part=slice(0, 2)):
                                c.start()
                            return
                        mid = (lo + hi) // 2
                        jax.lax.cond(
                            m_i < m_cands[mid],
                            lambda: walk(lo, mid),
                            lambda: walk(mid, hi),
                        )

                    walk(0, len(m_cands))
                    for c in slot_copies(k, part=slice(2, None)):
                        c.start()

                when(k, go)

            def body(k, refill=None):
                sl = k % S
                for c in slot_copies(k):
                    _wait(c, "e_wait")
                # After the wait, so the refill is ordered after the reads of entry k - 1's slot.
                if refill is not None:
                    refill()
                w_j = None
                if not is_shared(k):
                    i, s = entry_ids(k - 1)
                    # A masked sum, since a dynamic lane extract does not lower.
                    hit = jax.lax.broadcasted_iota(jnp.int32, (R, nexp), 1) == i
                    w_j = jnp.sum(jnp.where(hit, wts, 0.0), axis=1, keepdims=True)
                if CH_EXPERTS:
                    h = (
                        jnp.dot(x.astype(BF16), r8a[sl], preferred_element_type=F32)
                        * egsr[sl]
                    )
                    act = K.swiglu_clamped(
                        h[:, :moesh], h[:, moesh:], spec.swiglu_limit
                    )
                    y = (
                        jnp.dot(act.astype(BF16), r8d[sl], preferred_element_type=F32)
                        * edsr[sl]
                    )
                    return y if w_j is None else w_j * y
                if is_shared(k):
                    early[3].wait()
                    early[4].wait()
                    gs, dsc = s_sgu[...], s_sdn[...]
                else:
                    gs, dsc = egs[s], eds[s]
                h = K.matvec_fp8(x, r8a[sl, : 2 * moesh, :H], gs, blk)
                act = K.swiglu_clamped(h[:, :moesh], h[:, moesh:], spec.swiglu_limit)
                y = K.matvec_fp8(act, r8d[sl, :H, :moesh], dsc, blk)
                return y if w_j is None else w_j * y

            # Ring: entry k + S - 1 refills the slot entry k - 1 freed once entry k has landed,
            # so S - 1 experts stream while one computes.
            for k in range(1, min(S - 1, n_e)):
                start(k)
            if n_e > 1 and not CH_EXPERTS:
                early[1].wait()
                early[2].wait()
            if not guard:
                for k in range(n_e):
                    nxt = k + S - 1
                    refill = (lambda n=nxt: start(n)) if nxt < n_e else None
                    acc = acc + body(k, refill)
                    sinkhorn_bg(2)
                return allreduce(acc)

            # One loop body for the union entries: unrolling 8 * R of them (each with a
            # layer-select branch per period) spilled tens of MiB of VMEM at 32 rows.
            def _pad_macc(v):
                return jnp.pad(v, ((0, R_pad - R), (0, 0))) if R_pad > R else v

            macc[...] = _pad_macc(
                body(0, (lambda: start(S - 1)) if S - 1 < n_e else None)
            )
            ids_cp.wait()

            def entry(k, c):
                nxt = k + S - 1

                def refill():
                    pl.when(nxt < n_e)(lambda: start(nxt))

                def run():
                    macc[...] += _pad_macc(body(k, refill))

                when(k, run)
                return c

            jax.lax.fori_loop(1, n_e, entry, 0)
            sinkhorn_bg(2 * n_e)
            return allreduce(macc[...][:R] if R_pad > R else macc[...])

        def dense(x, d_i):
            _dma(w_dnsc.at[d_i], psc, sem2)
            h = mv_km(
                w_dgu, d_i, H, x, True, n_out=2 * ffnsh, scale=psc[:, : 2 * ffnsh]
            )
            act = K.swiglu_clamped(h[:, :ffnsh], h[:, ffnsh:], spec.swiglu_limit)
            return mv_km_allreduce(
                w_ddn, d_i, ffnsh, act, True, scale=psc[:, 2 * ffnsh : 2 * ffnsh + H]
            )

        def layer(
            streams,
            L,
            kind,
            mlp_kind,
            next_kda=None,
            prewarmed=False,
            par=None,
            moe_cands=None,
            kda_cands=None,
        ):
            """`next_kda`: start that KDA layer's qkv during this FFN; `prewarmed`: ours was started so."""
            slab_kind = f"{kind}_{'sparse' if mlp_kind == 'moe' else 'dense'}"
            par = L % 2 if par is None else par
            sm.i, smf.i = (0 if SLAB1 else par), par

            def prefetch(part):
                def go():
                    for c in slab_copies(L + 1, 1 - par, part):
                        c.start()

                if not isinstance(L, int):
                    pl.when(L + 1 < n_layers)(go)
                elif L + 1 < n_layers:
                    go()

            with _scope("slab"):
                if isinstance(L, int) and L == 0:
                    for c in slab_copies(L, par):
                        c.start()
                for c in slab_copies(L, par):
                    c.wait()
                # Single-buffered: the bf16 slab waits for this layer's last read (mhc_ffn).
                prefetch(slice(1, None) if SLAB1 else slice(None))
            if kind == "kda":
                if not prewarmed:
                    warm_km(w_kqkv, kda_ord(L), FP8_KDA)
            else:
                warm_km(w_qakv, dsa_ord(L), True)
            with _scope("mhc_attn"):
                posts, combs, x = mhc_rows(streams, "attn", slab_kind)
                x = K.rms_norm(
                    x, slab.get(sm, "input_layernorm").reshape(1, H), eps, BF16
                )
            with _scope(kind):
                a = (
                    (kda_batched if KG else kda)(
                        x, kda_ord(L), slab_kind, kda_cands or [kda_ord(L)]
                    )
                    if kind == "kda"
                    else dsa(x, dsa_ord(L))
                )
            with _scope("combine"):
                streams = combine_rows(posts, combs, a, streams)

            early = moe_early(moe_ord(L)) if mlp_kind == "moe" else None
            if next_kda is not None:
                warm_km(w_kqkv, kda_ord(next_kda), FP8_KDA)
            with _scope("mhc_ffn"):
                posts, combs, x = mhc_rows(streams, "ffn", slab_kind)
                x = K.rms_norm(
                    x, slab.get(sm, "post_attention_layernorm").reshape(1, H), eps, BF16
                )
            if SLAB1:
                prefetch(slice(0, 1))
            with _scope(mlp_kind):
                m = (
                    moe(x, moe_ord(L), slab_kind, early, moe_cands or [moe_ord(L)])
                    if mlp_kind == "moe"
                    else dense(x, L)
                )
            with _scope("combine"):
                return combine_rows(posts, combs, m, streams)

        if TABW:
            # Every request's page table, once per step: a DMA per request row.
            tcp = [
                pltpu.make_async_copy(tab_ref.at[b], tab_sm.at[pl.ds(b, 1)], sem)
                for b in range(B)
            ]
            for c in tcp:
                c.start()
            for c in tcp:
                c.wait()
        # Zero-initialize HBM outputs for any DSA layers skipped by a truncated `n_layers`.
        n_dsa_run = sum(
            1
            for L in range(n_layers)
            if spec.layer_types[L] == "deepseek_sparse_attention"
        )
        if n_dsa_run < n_dsa:
            sendb[:, pl.ds(0, kvl)] = jnp.zeros((R, kvl), BF16)
            sendb[:, pl.ds(kvl, 2 * idh)] = jnp.zeros((R, 2 * idh), BF16)
            stg_npk[0] = jnp.zeros((8, idh), F32)
            for d in range(n_dsa_run, n_dsa):
                _dma(sendb.at[:, pl.ds(0, kvl)], o_nkv.at[d], sem)
                _dma(sendb.at[:, pl.ds(kvl, 2 * idh)], o_nraw.at[d], sem)
                for b in range(B):
                    _dma(stg_npk.at[0], o_npk.at[d, b], sem)
        n_dense = min(spec.first_k_dense_replace, n_layers)
        # No next_kda: the dense MLP occupies the K-major ring.
        for L in range(n_dense):
            streams = layer(streams, L, "kda", "dense")

        full_periods = min(
            cfg.n_periods, max(0, (n_layers - spec.first_k_dense_replace) // 4)
        )
        f0 = spec.first_k_dense_replace

        def cands(j):
            return [moe_ord(f0 + 4 * q + j) for q in range(full_periods)]

        def kcands(j):
            return [kda_ord(f0 + 4 * q + j) for q in range(full_periods)]

        def period(p, s_):
            base = f0 + 4 * p
            # Unrolled: the layer is known, so one candidate and no select branches.
            mc = (lambda j: [moe_ord(base + j)]) if isinstance(p, int) else cands
            kc = (lambda j: [kda_ord(base + j)]) if isinstance(p, int) else kcands
            s_ = layer(
                s_,
                base,
                "dsa",
                "moe",
                next_kda=base + 1,
                par=f0 % 2,
                moe_cands=mc(0),
            )
            s_ = layer(
                s_,
                base + 1,
                "kda",
                "moe",
                next_kda=base + 2,
                prewarmed=True,
                par=(f0 + 1) % 2,
                moe_cands=mc(1),
                kda_cands=kc(1),
            )
            s_ = layer(
                s_,
                base + 2,
                "kda",
                "moe",
                next_kda=base + 3,
                prewarmed=True,
                par=(f0 + 2) % 2,
                moe_cands=mc(2),
                kda_cands=kc(2),
            )
            s_ = layer(
                s_,
                base + 3,
                "kda",
                "moe",
                prewarmed=True,
                par=(f0 + 3) % 2,
                moe_cands=mc(3),
                kda_cands=kc(3),
            )
            return s_

        if cfg.unroll_periods:
            for p in range(full_periods):
                streams = period(p, streams)
        elif full_periods > 0:
            streams = jax.lax.fori_loop(0, full_periods, period, streams)

        for L in range(spec.first_k_dense_replace + 4 * full_periods, n_layers):
            kind = "kda" if spec.layer_types[L] == "linear_attention" else "dsa"
            streams = layer(streams, L, kind, "moe")

        _dma(w_fnorm, fnv, sem)
        hidden = K.rms_norm(
            sum_streams([x_.astype(F32) for x_ in streams]) / N,
            fnv[...],
            eps,
            BF16,
        )
        # The MTP draft reads this hidden (serving captures the same tensor).
        store_hbm_rows(hidden, o_hidden)
        mv_km(w_lm, 0, H, hidden, out=o_logits)

    if not cfg.ch_experts:
        raise NotImplementedError("the per-layer expert refs need ch_experts")
    n_moe = sum(t == "sparse" for t in spec.mlp_layer_types)
    names = list(inspect.signature(kernel).parameters)
    n_in = names.index("o_logits")
    # Per-layer arrays arrive as flat runs, in this order, after the packed weights.
    lists = [
        ("p_nope", n_dsa),
        ("p_raw", n_dsa),
        ("p_rec", n_dsa),
        ("p_tmp", n_kda),
        ("p_cnv", n_kda),
        ("w_egu", n_moe),
        ("w_edn", n_moe),
    ]
    listed = {n for n, _ in lists}
    packed = [n for n in names[:n_in] if n not in listed]

    def entry(*refs):
        """Inputs, pools, then the per-layer expert refs; outputs and scratch."""
        k = len(packed)
        bound = dict(zip(packed, refs[:k]))
        for n, cnt in lists:
            bound[n] = list(refs[k : k + cnt])
            k += cnt
        bound.update(zip(names[n_in:], refs[k:]))
        return kernel(**bound)

    entry.lists = lists
    return entry
