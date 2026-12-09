from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from . import decode as D
from . import pools as PL
from .writeback import row_write_call

# Must match the argument order of `decode.kernel`.
WEIGHT_ORDER = [
    "embed_tokens",
    "lm_head",
    "final_norm",
    "smalls",
    "smalls_f32",
    "kda_qkv",
    "kda_o",
    "kda_fg_b",
    "kda_dt_bias",
    "kda_conv",
    "kda_b",
    "kda_a_log",
    "dsa_qakv",
    "dsa_q_b",
    "dsa_kv_b",
    "dsa_o",
    "dsa_scale",
    "indexer_wq_b",
    "moe_router",
    "expert_gate_up",
    "expert_gate_up_scale",
    "expert_down",
    "expert_down_scale",
    "shared_gate_up",
    "shared_gate_up_scale",
    "shared_down",
    "shared_down_scale",
    "dense_gate_up",
    "dense_down",
    "dense_scale",
    "kda_scale",
]

# sglang's per-layer expert tensors: lists in `weights`, passed after the pools.
EXPERT_LISTS = ("expert_gate_up", "expert_down")
PACKED_ORDER = [n for n in WEIGHT_ORDER if n not in EXPERT_LISTS]

# Serving's per-layer pools, in the order the kernel takes them (one array per layer).
POOL_ORDER = ("nope", "raw", "records", "temporal", "conv")
# The pools the step returns (donated); the megakernel writes the KDA pools in place.
OUT_POOLS = ("nope", "raw", "records")

# K-major packed weights ([L, slots, rows, cols]) hold each rank's blocks on the slot axis.
_REPLICATED = {
    "final_norm": 2,
    "smalls": 3,
    "smalls_f32": 3,
    "moe_router": 3,
    "dsa_qakv": 4,
    "indexer_wq_b": 4,
}
_SPLIT = {
    "embed_tokens": (2, 1),
    "lm_head": (4, 1),
    "kda_qkv": (4, 1),
    "kda_o": (4, 1),
    "kda_fg_b": (3, 1),
    "kda_dt_bias": (3, 2),
    "kda_conv": (4, 3),
    "kda_b": (3, 1),
    "kda_a_log": (3, 2),
    "kda_scale": (3, 2),
    "dsa_q_b": (4, 1),
    "dsa_kv_b": (3, 1),
    "dsa_o": (4, 1),
    "dsa_scale": (3, 2),
    "expert_gate_up": (3, 2),
    "expert_gate_up_scale": (2, 1),
    "expert_down": (3, 1),
    "expert_down_scale": (2, 1),
    "shared_gate_up": (3, 2),
    "shared_gate_up_scale": (2, 1),
    "shared_down": (3, 1),
    "shared_down_scale": (2, 1),
    "dense_gate_up": (4, 1),
    "dense_down": (4, 1),
    "dense_scale": (3, 2),
}
# Each rank holds its own shard of the mamba state; the DSA pools are replicated.
_POOL_SPECS = {
    "nope": P(None, None, None, None),
    "raw": P(None, None, None),
    "records": P(None, None, None, None),
    "temporal": P(None, D.AXIS, None, None),
    "conv": P(None, None, None, D.AXIS),
}


def weight_spec(name: str) -> P:
    if name in _REPLICATED:
        return P(*([None] * _REPLICATED[name]))
    ndim, axis = _SPLIT[name]
    parts = [None] * ndim
    parts[axis] = D.AXIS
    return P(*parts)


def _scatter_index_rows(spec, cfg, meta, pos, tab, nraw, nrec, raw, rec, role=0):
    """Write the step's raw index rows and the records of the pools it closes with
    XLA scatters (sub-tile slices a DMA cannot address); dropped rows get a page past
    the pool. A split index-key cache takes a record only on the rank holding its pool."""
    R, Q, B = cfg.rows, cfg.n_query, cfg.n_req
    ps, kp, pps = cfg.page_size, spec.index_kpool, cfg.pages_per_seq
    r = jnp.arange(R, dtype=jnp.int32)
    b, qi = r // Q, r % Q
    live = b < meta[0]
    tok = pos[b] + qi
    if cfg.raw_ring_pages_cnt:
        raw_base = meta[D.META_RAW_BASE + b]
        tpage = jnp.where(live, raw_base + (tok // ps) % cfg.raw_ring_pages_cnt, -1)
    else:
        tpage = jnp.where(live, tab[b * pps + jnp.minimum(tok // ps, pps - 1)], -1)
    fp0, fresh = PL.closing_pools(pos[b], Q, kp)
    ptok = (fp0 + qi) * kp
    rpage = jnp.where(
        live & (qi < fresh), tab[b * pps + jnp.minimum(ptok // ps, pps - 1)], -1
    )
    ri = (ptok % ps) // kp
    if cfg.index_shards > 1:
        own = ps // kp // cfg.index_shards  # pools per page per rank
        rpage = jnp.where(ri // own == role, rpage, -1)
        ri = ri % own
    # mode="drop" drops a page past the pool; a negative page would wrap to the last one.
    tpage = jnp.where(tpage < 0, raw[0].shape[0], tpage)
    rpage = jnp.where(rpage < 0, rec[0].shape[0], rpage)
    raw_out = [
        raw[d].at[tpage, tok % ps].set(nraw[d], mode="drop") for d in range(len(raw))
    ]
    rec_out = [
        rec[d].at[rpage, ri // 4, ri % 4].set(nrec[d], mode="drop")
        for d in range(len(rec))
    ]
    return raw_out, rec_out


def step_inputs(
    input_ids,
    positions,
    page_indices,
    req_rows,
    slot_map,
    v2p,
    read_offsets,
    *,
    q,
    bucket,
    pages_per_seq,
    window_start,
    checkpoint_width,
    raw_ring_pages_cnt,
    meta_head,
):
    """The kernel's int32 SMEM inputs for one call's n = len(req_rows) requests, padded to
    `bucket` requests, from serving's tensors (any int dtype; `page_indices` may be longer
    than n requests): `ops._step_inputs_op` inside the step's program."""
    i32 = jnp.int32
    n = req_rows.shape[0]

    def pad(t, m):
        return jnp.pad(t, (0, m - t.shape[0]))

    req = req_rows.astype(i32)
    # meta: n, reserved words up to meta_head, then each request's first raw-ring page.
    head = jnp.zeros((meta_head,), i32).at[0].set(n)
    meta = jnp.concatenate([head, pad(req * raw_ring_pages_cnt, bucket)])
    tok = pad(input_ids.astype(i32), bucket * q)
    pos = pad(positions.astype(i32).reshape(n, q)[:, 0], bucket)
    tab = pad(page_indices[: n * pages_per_seq].astype(i32), bucket * pages_per_seq)
    slots = slot_map.astype(i32)[req]
    if v2p is not None:
        slots = v2p.astype(i32)[slots]
    if read_offsets is None:
        # No checkpoint windows (no spec): the slot's own row is read and written.
        srow, ckrow = slots, slots
    else:
        bases = window_start + jnp.maximum(req, 0) * checkpoint_width
        offsets = read_offsets.astype(i32)[slots]
        srow = jnp.where(offsets < 0, slots, bases + offsets)
        steps = jnp.arange(checkpoint_width, dtype=i32)
        ckrow = (bases[:, None] + steps[None, :]).reshape(-1)
    return tok, pos, meta, tab, pad(srow, bucket), pad(ckrow, bucket * q)


def make_decode(spec, layout, small_map, small_f32_map, mesh, cfg: D.KernelConfig):
    """`shard(step_inputs, init_streams, weights, pools, role) -> (logits, hidden,
    {nope, raw, records})`; logits are gathered to the full vocab. The KDA checkpoints are
    written into the input pools in place (not outputs)."""
    tp = layout.tp
    slab = D.SlabIndex(small_map, small_f32_map, spec)
    kernel = D.build(spec, layout, cfg, slab)
    write_rows = row_write_call(spec, cfg, tp)
    n_dsa, n_kda = len(spec.dsa_layers), len(spec.kda_layers)
    n_moe = sum(t == "sparse" for t in spec.mlp_layer_types)
    n_w = len(PACKED_ORDER)
    n_pool = 3 * n_dsa + 2 * n_kda
    R, Q, B = cfg.rows, cfg.n_query, cfg.n_req
    H = spec.hidden_size
    rec_bytes = PL.record_bytes(spec.index_head_dim)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    anyspace = pl.BlockSpec(memory_space=pl.ANY)
    # tok, pos, meta, tab (HBM), srow, ckrow, k_scales, init_streams (HBM)
    in_specs = [smem, smem, smem, anyspace, smem, smem, smem, anyspace] + [anyspace] * (
        n_w + n_pool + len(EXPERT_LISTS) * n_moe
    )
    out_shape = (
        jax.ShapeDtypeStruct((R, layout.vocab_padded // tp), jnp.bfloat16),
        jax.ShapeDtypeStruct((R, H), jnp.bfloat16),
        jax.ShapeDtypeStruct((n_dsa, R, spec.kv_lora_rank), jnp.bfloat16),
        jax.ShapeDtypeStruct((n_dsa, R, 2 * spec.index_head_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((n_dsa, B, 8, spec.index_head_dim), jnp.float32),
    )
    out_specs = (anyspace,) * len(out_shape)
    call = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=D.scratch_shapes(spec, layout, cfg),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=cfg.vmem_mib * 2**20),
        name=f"glm_flash_mk_r{R}_q{Q}",
    )

    def body(
        tok,
        pos,
        meta,
        tab,
        srow,
        ckrow,
        k_scales,
        init_streams,
        warrays,
        pools,
        role_arr,
    ):
        ws = [warrays[n] for n in PACKED_ORDER]
        ps = [p for n in POOL_ORDER for p in pools[n]]
        experts = [w for n in EXPERT_LISTS for w in warrays[n]]
        # [n_req, 1, pages]: a request's row is a leading index, no tiled squeeze.
        tab_2d = tab.reshape(B, 1, cfg.pages_per_seq)
        out = call(
            tok,
            pos,
            meta,
            tab_2d,
            srow,
            ckrow,
            k_scales,
            init_streams,
            *ws,
            *ps,
            *experts,
        )
        logits, hidden, nkv, nraw, npk = out
        # Vocab shards gathered here: one program instead of a separate collective launch.
        logits = jax.lax.all_gather(logits, D.AXIS, axis=1, tiled=True)
        # f32 as the model path returns them: serving's accept programs are compiled for it.
        logits = logits.astype(jnp.float32)
        # fp8 bytes as the nope pool holds them: kv / k_scale per layer.
        nkv8 = (nkv.astype(jnp.float32) / k_scales[:, None, None]).astype(
            jnp.float8_e4m3fn
        )
        nkv8 = jax.lax.bitcast_convert_type(nkv8, jnp.uint8).reshape(n_dsa, R, 4, 128)
        # Rows past the pools a request closes are never scattered (qi >= fresh).
        nfp = min(Q, npk.shape[2])
        npk = jnp.pad(npk[:, :, :nfp], ((0, 0), (0, 0), (0, Q - nfp), (0, 0)))
        npk = npk.reshape(n_dsa, R, spec.index_head_dim)
        nrec = jnp.stack([PL.pool_records(npk[d], rec_bytes) for d in range(n_dsa)])
        raw_out, rec_out = _scatter_index_rows(
            spec,
            cfg,
            meta,
            pos,
            tab,
            nraw,
            nrec,
            pools["raw"],
            pools["records"],
            role=role_arr[0],
        )
        nope_out = write_rows(meta, pos, tab_2d, nkv8, *pools["nope"])
        return (
            logits,
            hidden,
            {"nope": list(nope_out), "raw": raw_out, "records": rec_out},
        )

    wspec = {n: weight_spec(n) for n in PACKED_ORDER}
    wspec.update({n: [weight_spec(n)] * n_moe for n in EXPERT_LISTS})
    pspec = {
        n: [_POOL_SPECS[n]] * (n_dsa if n in ("nope", "raw", "records") else n_kda)
        for n in POOL_ORDER
    }
    out_pspec = {n: pspec[n] for n in OUT_POOLS}
    shard = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(
            P(),
            P(),
            P(),
            P(),
            P(),
            P(),
            P(),
            P(None, None),
            wspec,
            pspec,
            P(D.AXIS),
        ),
        out_specs=(P(None, None), P(None, None), out_pspec),
        check_vma=False,
    )
    return _Step(shard=shard, wspec=wspec, pspec=pspec)


class _Step:
    def __init__(self, **kw):
        self.__dict__.update(kw)
