# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit c78529c; modified.
# Source: src/vllm_torchtpu/megakernel/kimi_k3/kernels/rank_loader.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Streaming per-rank readers for the TP32 pre-shards (decode and prefill).

Both megakernels read the same pre-sharded rank directories
(``<presharded>/rankNN/{index.json, dense.bin, expert_*.bin}``); the prefill
additionally reads the SP projection cache
(``latent_down.bin``, ``latent_up.bin``, ``shared_{gu,down}_{0,1}.bin``).
Seeks and mmap page faults are slow on network storage, so reads are mostly
large sequential ``readinto`` calls on separate handles, straight into the
numpy array the caller keeps (the regrouped EP16/EP32 expert parts slice
memory-mapped shards instead).

The iterators yield ``(group, name, array)`` host arrays for one rank, in
the per-rank layout the kernels consume (no leading rank axis). They are
independent of JAX so a vLLM worker can upload them through torch, and
:func:`to_device` builds the kernels' rank-leading global arrays from them.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CHUNK = 64 << 20
EXPERT_FAMILIES = ("expert_gu", "expert_gus", "expert_down", "expert_ds")
PREFILL_COMMON = (
    "attn_res",
    "attn_norm",
    "mlp_res",
    "ffn_norm",
    "dense_gu",
    "dense_down",
)
PREFILL_IO = ("embedding", "lm_head", "output_res", "final_norm")
PREFILL_KDA = (
    "k_gate",
    "k_fb",
    "k_projection",
    "k_conv",
    "k_a_log",
    "k_dt",
    "k_norm",
    "k_o",
)
PREFILL_MLA = ("m_qa", "m_qb", "m_ka", "m_kb", "m_gate", "m_qnorm", "m_knorm", "m_o")
PREFILL_MOE_DENSE = ("router", "router_bias", "latent_norm")


def _dtype(name: str) -> np.dtype:
    if name == "bfloat16":
        import ml_dtypes

        return np.dtype(ml_dtypes.bfloat16)
    return np.dtype(name)


STREAMS = 16  # handles per contiguous range
MIN_STREAM_BYTES = 256 << 20


def _read_range(path: Path, offset: int, view: memoryview) -> None:
    with open(path, "rb", buffering=0) as handle:
        handle.seek(offset)
        position = 0
        while position < len(view):
            count = handle.readinto(view[position : position + CHUNK])
            if not count:
                raise EOFError(f"{path}: short read at {offset + position}")
            position += count


def read_into(
    path: Path, offset: int, out: np.ndarray, streams: int | None = None
) -> np.ndarray:
    """Fill ``out`` (C-contiguous) from ``path`` at ``offset``: ``streams``
    handles (default ``STREAMS``), each reading its own contiguous
    part sequentially. Network storage throughput scales with handles, not
    with threads sharing one."""
    view = memoryview(out.reshape(-1).view(np.uint8))
    streams = max(1, min(streams or STREAMS, len(view) // MIN_STREAM_BYTES))
    if streams == 1:
        _read_range(path, offset, view)
        return out
    step = -(-len(view) // streams)
    step = -(-step // CHUNK) * CHUNK
    parts = [(start, view[start : start + step]) for start in range(0, len(view), step)]
    with ThreadPoolExecutor(len(parts)) as pool:
        list(pool.map(lambda part: _read_range(path, offset + part[0], part[1]), parts))
    return out


def read_array(path: Path, offset: int, shape, dtype) -> np.ndarray:
    return read_into(
        path,
        offset,
        np.empty(tuple(shape), _dtype(dtype) if isinstance(dtype, str) else dtype),
    )


class RankDir:
    """One rank's pre-shard directory and its index."""

    def __init__(self, presharded, rank: int, layers: int = 93):
        self.path = Path(presharded) / f"rank{rank:02d}"
        self.index = json.loads((self.path / "index.json").read_text())
        if self.index.get("rank") != rank or self.index.get("layers") != layers:
            raise ValueError(f"unexpected pre-shard index in {self.path}")
        self.families = self.index["families"]

    def spec(self, name):
        return self.families[name]

    def dense_names(self):
        return [
            name
            for name, spec in self.families.items()
            if spec.get("file") == "dense.bin"
        ]

    def read_dense(self, name) -> np.ndarray:
        spec = self.families[name]
        return read_array(
            self.path / "dense.bin", spec["offset"], spec["shape"], spec["dtype"]
        )

    def read_dense_all(self) -> dict[str, np.ndarray]:
        """Every dense family in one sequential pass over ``dense.bin``."""
        spec_of = {name: self.families[name] for name in self.dense_names()}
        order = sorted(spec_of, key=lambda n: spec_of[n]["offset"])
        end = max(
            spec_of[n]["offset"]
            + int(np.prod(spec_of[n]["shape"])) * _dtype(spec_of[n]["dtype"]).itemsize
            for n in order
        )
        raw = read_into(self.path / "dense.bin", 0, np.empty(end, np.uint8))
        result = {}
        for name in order:
            spec = spec_of[name]
            dtype = _dtype(spec["dtype"])
            count = int(np.prod(spec["shape"]))
            result[name] = (
                raw[spec["offset"] : spec["offset"] + count * dtype.itemsize]
                .view(dtype)
                .reshape(spec["shape"])
            )
        return result

    def expert_parts(self, name):
        """``(label, nbytes, reader)`` per file of an expert family, in layer
        order; ``label`` is ``name@index/count`` (see ``join_parts``)."""
        spec = self.families[name]
        shape = tuple(spec["shape"])
        dtype = _dtype(spec["dtype"])
        per_layer = int(np.prod(shape[1:])) * dtype.itemsize
        count = len(spec["files"])
        for index, (filename, (lo, hi)) in enumerate(
            zip(spec["files"], spec["layer_ranges"])
        ):

            def reader(filename=filename, lo=lo, hi=hi):
                return read_into(
                    self.path / filename, 0, np.empty((hi - lo, *shape[1:]), dtype)
                )

            yield f"{name}@{index}/{count}", (hi - lo) * per_layer, reader


# Host bytes one rank may hold in flight while loading. Eight ranks share a
# host; larger budgets can push a NUMA node into direct reclaim and evict the
# page cache that keeps restarts warm.
INFLIGHT_BYTES = 16 << 30


def _budgeted(jobs):
    """Run ``(key, nbytes, fn)`` jobs on threads with at most ``budget`` bytes
    in flight (one job always may run), yielding ``(key, result)`` in job
    order; a job's bytes are released when the caller resumes after it."""
    jobs = list(jobs)
    with ThreadPoolExecutor(8) as pool:
        pending: list = []  # (key, nbytes, future) in submission order
        inflight = 0
        next_job = 0

        def fill():
            nonlocal inflight, next_job
            while next_job < len(jobs):
                key, nbytes, fn = jobs[next_job]
                if pending and inflight + nbytes > INFLIGHT_BYTES:
                    return
                pending.append((key, nbytes, pool.submit(fn)))
                inflight += nbytes
                next_job += 1

        fill()
        while pending:
            key, nbytes, future = pending.pop(0)
            result = future.result()
            yield key, result
            del result
            inflight -= nbytes
            fill()


def _dense_bytes(rank_dir: RankDir) -> int:
    specs = [rank_dir.families[n] for n in rank_dir.dense_names()]
    return max(
        s["offset"] + int(np.prod(s["shape"])) * _dtype(s["dtype"]).itemsize
        for s in specs
    )


def _family_bytes(spec) -> int:
    return int(np.prod(spec["shape"])) * _dtype(spec["dtype"]).itemsize


def _experts_at(
    presharded, rank: int, layers: int, rank_dir: RankDir, ep: int, split: bool
):
    """``rank``'s expert-family read jobs, largest family first, one per file
    (``family@index/count``): its sibling-steal EP8/TP4 shards, those of
    pre-shard directory ``expert_steal.expert_directory(rank)`` on the same
    host."""
    if ep != 8 or not split:
        raise NotImplementedError("the K3.1 programs read EP8 experts per file")
    from sglang_tpu.k3_programs.kimi_k3.kernels.expert_steal import expert_directory

    steal_dir = RankDir(presharded, expert_directory(rank), layers)
    for name in sorted(
        EXPERT_FAMILIES, key=lambda n: -_family_bytes(steal_dir.spec(n))
    ):
        yield from steal_dir.expert_parts(name)


def iter_decode_rank(
    presharded, rank: int, *, layers: int = 93
) -> Iterator[tuple[str, str, np.ndarray]]:
    """The decode megakernel's weights for ``rank`` (MXFP4 experts as stored).

    Yields ``("decode", name, array)``: the four packed expert families
    (largest first; one array per file, named ``family@index/count``, layer
    ranges in order -- the caller joins them),
    then every dense family, with the indexer's
    (:func:`decode_indexer_families`), the copy-free conversions
    (:func:`copy_free_families`) and ``latent_up_tp``
    (:func:`token_parallel_up_family`), with at most
    ``INFLIGHT_BYTES`` of host buffers in flight.
    """
    rank_dir = RankDir(presharded, rank, layers)
    jobs = list(_experts_at(presharded, rank, layers, rank_dir, 8, True))
    jobs.append(("dense", _dense_bytes(rank_dir), rank_dir.read_dense_all))
    for key, value in _budgeted(jobs):
        if key != "dense":
            yield "decode", key, value
            continue
        families = value
        families.update(decode_indexer_families(families, rank))
        families.update(copy_free_families(families))
        families["latent_up_tp"] = token_parallel_up_family(presharded, rank, layers)
        for name, family in families.items():
            yield "decode", name, family


def token_parallel_up_family(presharded, rank: int, layers: int = 93) -> np.ndarray:
    """``latent_up_tp`` (the token-parallel MoE tail at 8 rows) for ``rank``:
    latent_up block ``2 * host + core``, the pre-shard's host-0 rank of that
    lane."""
    from sglang_tpu.k3_programs.kimi_k3.kernels.load import token_parallel_up_block

    return RankDir(presharded, token_parallel_up_block(rank), layers).read_dense(
        "latent_up"
    )


# The decode families converted at load (relayout-free in the megakernel): the norm stacks to FP32 and the KDA filter, decay rate and time-step
# bias to FP32 [layers, 1, width] rows (copy_free_families).
COPY_FREE_NORMS = ("attn_norm", "ffn_norm", "m_qnorm", "m_knorm", "final_norm")
COPY_FREE_KDA = ("k_conv", "k_a_log", "k_dt")


def copy_free_families(families: dict) -> dict:
    """The decode's copy-free families from the pre-shard's: the norm stacks (``COPY_FREE_NORMS``) as FP32, the
    KDA filter ``k_conv [layers, 4, 3, 3, 128]`` as ``[layers, 1, 4608]``,
    the time-step bias ``k_dt [layers, 3, 128]`` as ``[layers, 1, 384]`` and
    the decay rate ``k_a_log [layers, 3, 1]`` as ``[layers, 1, 384]`` with
    each head's value on its 128 lanes, all FP32 (the same values)."""
    result = {
        name: np.ascontiguousarray(families[name], np.float32)
        for name in COPY_FREE_NORMS
        if name in families
    }
    for name in ("k_conv", "k_dt"):
        if name in families:
            value = np.ascontiguousarray(families[name], np.float32)
            result[name] = value.reshape(value.shape[0], 1, -1)
    if "k_a_log" in families:
        decay = np.asarray(families["k_a_log"], np.float32)
        result["k_a_log"] = np.ascontiguousarray(
            np.repeat(decay.reshape(decay.shape[0], 1, -1), 128, axis=-1)
        )
    return result


def decode_indexer_families(families: dict, rank: int) -> dict:
    """Kimi-K3.1's decode indexer weights from the pre-shard's, in place of
    ``d_wk`` / ``d_wproj`` (popped from ``families``; the prefill reads them
    itself): ``d_wks`` (``dsa_decode.key_weight``: the rank's index-key dims
    over DCP32, the rank holding index head ``rank``'s ``d_wqb``) and
    ``d_wpt`` (``dsa_decode.gate_weight``, every rank)."""
    from sglang_tpu.k3_programs.kimi_k3.kernels.dsa_decode import (
        gate_weight,
        key_weight,
    )

    wk, wproj = families.pop("d_wk"), families.pop("d_wproj")
    layers = range(wk.shape[0])
    return {
        "d_wks": np.stack([key_weight(wk[i], rank % 32, 32) for i in layers]),
        "d_wpt": np.stack([gate_weight(wproj[i]) for i in layers]),
    }


def _sequence_parallel_output(
    own: np.ndarray, peer_dir: RankDir, name: str, rank: int
) -> np.ndarray:
    """Prefill TP32 output projection from the chip pair's decode shards."""
    pair, part = divmod(rank, 2)
    rows = slice(part * 384, (part + 1) * 384)
    peer = peer_dir.read_dense(name)
    halves = (own, peer) if rank % 2 == 0 else (peer, own)
    return np.ascontiguousarray(np.concatenate([h[:, rows] for h in halves], axis=-1))


def iter_prefill_rank(
    presharded,
    projection_cache,
    rank: int,
    *,
    layers: int = 93,
    split_experts: bool = False,
) -> Iterator[tuple[str, str, np.ndarray]]:
    """The prefill stack's weights for ``rank``.

    Yields ``(group, name, array)`` with ``group`` in io/common/kda/mla/moe
    (per-rank arrays, without the rank axis); expert families first
    (``split_experts``: per file, as in :func:`iter_decode_rank`).
    """
    rank_dir = RankDir(presharded, rank, layers)
    peer_dir = RankDir(presharded, rank ^ 1, layers)
    cache = Path(projection_cache)
    layout = json.loads((cache / "layout.json").read_text())
    if layout.get("layers") != layers:
        raise ValueError(f"unexpected projection cache {cache}")

    def projection(name):
        spec = layout["families"][name]
        return read_array(cache / spec["file"], 0, spec["shape"], spec["dtype"])

    parity = rank % 2

    def cached(name):
        spec = layout["families"][name]
        return (
            int(np.prod(spec["shape"])) * _dtype(spec["dtype"]).itemsize,
            lambda: projection(name),
        )

    jobs: list[tuple] = list(
        _experts_at(
            presharded,
            rank,
            layers,
            rank_dir,
            8,
            split_experts,
        )
    )
    jobs.append(("dense", _dense_bytes(rank_dir), rank_dir.read_dense_all))
    for name, source in (
        ("latent_down", "latent_down"),
        ("latent_up", "latent_up"),
        ("shared_gu", f"shared_gu_{parity}"),
        ("shared_down", f"shared_down_{parity}"),
    ):
        nbytes, fn = cached(source)
        jobs.append((name, nbytes, fn))
    for key, value in _budgeted(jobs):
        if key != "dense":
            yield "moe", key, value
            continue
        families = value
        del value
        for name in PREFILL_IO:
            yield "io", name, families[name]
        for name in PREFILL_COMMON:
            yield "common", name, families[name]
        for name in PREFILL_KDA:
            family = families[name]
            if name == "k_o":
                family = _sequence_parallel_output(family, peer_dir, "k_o", rank)
            yield "kda", name, family
        for name in PREFILL_MLA:
            family = families[name]
            if name == "m_o":
                family = _sequence_parallel_output(family, peer_dir, "m_o", rank)
            yield "mla", name, family
        for name in ("d_wk", "d_knorm", "d_wqb", "d_wproj"):  # the DSA indexer
            if name in families:
                yield "mla", name, families[name]
        for name in PREFILL_MOE_DENSE:
            yield "moe", name, families[name]
        del families


def to_device(mesh, iterator_for_rank, *, axis=None, ranks_in_flight: int = 8):
    """Global rank-leading JAX arrays ``{group: {name: [32, ...]}}`` from a
    per-rank iterator, for this process's devices of ``mesh``."""
    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    axis = axis or mesh.axis_names[0]
    devices = list(mesh.devices.flat)
    local = [
        rank
        for rank, device in enumerate(devices)
        if device.process_index == jax.process_index()
    ]
    per_rank: dict[int, dict] = {}
    lock = threading.Lock()

    def load(rank):
        result: dict = {}
        for group, name, value in iterator_for_rank(rank):
            array = jax.device_put(value[None], devices[rank])
            array.block_until_ready()
            result.setdefault(group, {})[name] = array
            del value
        with lock:
            per_rank[rank] = result

    with ThreadPoolExecutor(min(ranks_in_flight, len(local))) as pool:
        list(pool.map(load, local))
    sharding = NamedSharding(mesh, P(axis))
    sample = per_rank[local[0]]
    return {
        group: {
            name: jax.make_array_from_single_device_arrays(
                (len(devices), *sample[group][name].shape[1:]),
                sharding,
                [per_rank[rank][group][name] for rank in local],
            )
            for name in names
        }
        for group, names in sample.items()
    }
