# SPDX-License-Identifier: Apache-2.0
"""Torch custom-op wrapper for TP-sharded quaternary-search TPU sampling."""

# NOTE: no `from __future__ import annotations` — torch_tpu's
# _infer_static_argnums checks `annotation is jax.Array`.
from collections.abc import Callable
from threading import Lock

import torch

from sglang_tpu.kernels.sharded_quaternary_sampling import (
    SUPPORTED_SHARDED_WORLD_SIZES,
)
from sglang_tpu.row_pad import pad_rows, row_bucket
from sglang_tpu.top_k import TpuVocabShard, _pallas_shards_cover_vocab

_OPS: dict[int, Callable] = {}
_OPS_LOCK = Lock()


def _build_op(world_size: int) -> Callable:
    import jax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.kernels.sharded_quaternary_sampling import (
        sharded_quaternary_sample as sharded_quaternary_sample_kernel,
    )
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = (
        torch.tpu.pallas.get_pallas_mesh(("model",), (world_size,))
        if world_size > 1
        else None
    )
    tp_axis_name = "model" if world_size > 1 else None

    def _local(
        local_logits: jax.Array,
        temperatures: jax.Array,
        top_ks: jax.Array,
        top_ps: jax.Array,
        min_ps: jax.Array,
        seed0: jax.Array,
        seed1: jax.Array,
        org_vocab_size: int,
        global_vocab_size: int,
        org_vocab_padded_count: int,
        need_top_k: int,
        need_top_p: int,
        need_min_p: int,
    ) -> jax.Array:
        return sharded_quaternary_sample_kernel(
            local_logits,
            temperatures,
            top_ks,
            top_ps,
            min_ps,
            seed0,
            seed1,
            org_vocab_size=org_vocab_size,
            global_vocab_size=global_vocab_size,
            org_vocab_padded_count=org_vocab_padded_count,
            world_size=world_size,
            need_top_k=bool(need_top_k),
            need_top_p=bool(need_top_p),
            need_min_p=bool(need_min_p),
            tp_axis_name=tp_axis_name,
        )

    if mesh is not None:
        in_specs = (
            P(None, "model"),
            P(),
            P(),
            P(),
            P(),
            P(),
            P(),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        fn = jax.shard_map(
            _local,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=P(),
            check_vma=False,
        )
    else:
        in_specs = None
        fn = _local

    def _wrapped(
        local_logits: jax.Array,
        temperatures: jax.Array,
        top_ks: jax.Array,
        top_ps: jax.Array,
        min_ps: jax.Array,
        seed0: jax.Array,
        seed1: jax.Array,
        org_vocab_size: int,
        global_vocab_size: int,
        org_vocab_padded_count: int,
        need_top_k: int,
        need_top_p: int,
        need_min_p: int,
    ) -> jax.Array:
        return fn(
            local_logits,
            temperatures,
            top_ks,
            top_ps,
            min_ps,
            seed0,
            seed1,
            org_vocab_size,
            global_vocab_size,
            org_vocab_padded_count,
            need_top_k,
            need_top_p,
            need_min_p,
        )

    op = cpu_export_jax_op(
        f"sglang_tpu_pallas::sharded_quaternary_sample_tp{world_size}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=in_specs,
        # 1-tuple required: P() is an empty tuple (falsy in cpu_export_jax_op).
        output_partition_specs=(P(),) if mesh is not None else None,
    )

    def _fake(
        local_logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        seed0: torch.Tensor,
        seed1: torch.Tensor,
        org_vocab_size: int,
        global_vocab_size: int,
        org_vocab_padded_count: int,
        need_top_k: int,
        need_top_p: int,
        need_min_p: int,
    ):
        del (
            temperatures,
            top_ks,
            top_ps,
            min_ps,
            seed0,
            seed1,
            org_vocab_size,
            global_vocab_size,
            org_vocab_padded_count,
            need_top_k,
            need_top_p,
            need_min_p,
        )
        return local_logits.new_empty((local_logits.shape[0],), dtype=torch.int32)

    op.register_fake(_fake)
    return op


def get_sharded_quaternary_sample_op(world_size: int) -> Callable:
    """Return the lazily registered custom op for one supported TP world size."""
    if world_size not in SUPPORTED_SHARDED_WORLD_SIZES:
        raise ValueError(
            f"sharded quaternary sampling does not support TP{world_size}"
        )
    op = _OPS.get(world_size)
    if op is not None:
        return op
    with _OPS_LOCK:
        op = _OPS.get(world_size)
        if op is None:
            op = _build_op(world_size)
            _OPS[world_size] = op
    return op


def register_sharded_quaternary_sample_op(world_size: int) -> None:
    """Pre-register the custom op schema before full-graph torch.compile tracing."""
    if world_size in SUPPORTED_SHARDED_WORLD_SIZES:
        get_sharded_quaternary_sample_op(world_size)


def _prepare_1d_param(
    tensor: torch.Tensor,
    name: str,
    rows: int,
    bucket: int,
    dtype: torch.dtype,
    fill: float | int = 0,
) -> torch.Tensor:
    flat = tensor.reshape(-1)
    if flat.shape[0] != rows:
        raise ValueError(f"{name} length {flat.shape[0]} does not match batch rows {rows}")
    return pad_rows(flat.to(dtype), bucket, fill=fill)


def tpu_sharded_quaternary_sample(
    local_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    *,
    shard: TpuVocabShard,
    world_size: int,
    need_top_k: bool,
    need_top_p: bool,
    need_min_p: bool,
    seed0: torch.Tensor | None = None,
    seed1: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample exact global token IDs from local TP-sharded logits.

    Rows are padded to a power-of-two bucket so XLA compiles once per bucket
    shape and sliced back to the caller's live row count. For ``world_size > 1``
    callers must supply TP-replicated ``seed0`` and ``seed1`` tensors.
    """
    if local_logits.device.type != "tpu":
        raise ValueError(
            f"tpu_sharded_quaternary_sample requires a TPU tensor, got {local_logits.device}"
        )
    if local_logits.ndim != 2:
        raise ValueError(
            f"tpu_sharded_quaternary_sample expects 2D logits, got shape {local_logits.shape}"
        )
    if local_logits.shape[1] != shard.width:
        raise ValueError(
            f"local_logits width {local_logits.shape[1]} != shard.width {shard.width}"
        )
    if not (0 <= shard.org_vocab_padded_count <= shard.width):
        raise ValueError(
            f"invalid org_vocab_padded_count={shard.org_vocab_padded_count} for shard.width={shard.width}"
        )
    if not _pallas_shards_cover_vocab(shard, world_size):
        raise ValueError("canonical shards do not cover the complete vocabulary")

    rows = local_logits.shape[0]
    if rows == 0:
        return local_logits.new_empty((0,), dtype=torch.int64)

    bucket = row_bucket(rows)
    device = local_logits.device
    if world_size > 1 and (seed0 is None or seed1 is None):
        raise ValueError(
            "world_size > 1 requires TP-replicated seed0 and seed1 tensors"
        )
    if seed0 is None:
        seed0_pad = torch.randint(0, 1 << 31, (bucket,), dtype=torch.int32, device=device)
    else:
        seed0_pad = _prepare_1d_param(seed0, "seed0", rows, bucket, torch.int32)
    if seed1 is None:
        seed1_pad = torch.randint(0, 1 << 31, (bucket,), dtype=torch.int32, device=device)
    else:
        seed1_pad = _prepare_1d_param(seed1, "seed1", rows, bucket, torch.int32)

    tokens = get_sharded_quaternary_sample_op(world_size)(
        pad_rows(local_logits, bucket),
        _prepare_1d_param(temperatures, "temperatures", rows, bucket, torch.float32, fill=1.0),
        _prepare_1d_param(top_ks, "top_ks", rows, bucket, torch.int32, fill=1),
        _prepare_1d_param(top_ps, "top_ps", rows, bucket, torch.float32, fill=1.0),
        _prepare_1d_param(min_ps, "min_ps", rows, bucket, torch.float32, fill=0.0),
        seed0_pad,
        seed1_pad,
        shard.org_vocab_size,
        shard.global_vocab_size,
        shard.org_vocab_padded_count,
        int(need_top_k),
        int(need_top_p),
        int(need_min_p),
    )
    if bucket != rows:
        tokens = tokens[:rows]
    return tokens.to(torch.int64)
