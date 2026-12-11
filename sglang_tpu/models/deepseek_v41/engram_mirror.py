# SPDX-License-Identifier: Apache-2.0
"""A device copy of the DeepSeek-V4.1 Engram history, and a verify's hash ids of
the HBM Engram layers computed from it on the device
(SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH, with SGLANG_TPU_DSV41_ENGRAM_HBM=first
or all).

The host history (``EngramHasher.history``) stays the source of truth for the
host-packed layers and the host-staged steps. The mirror tracks it two ways:

- a speculative verify's commit (``engram_host.defer_engram_commit``) is applied
  to the mirror on the device when it is queued, with the math of
  ``engram_host.commit_engram_history``; the host applies it at its next flush;
- every host write of the history first flushes the queued commits, so right
  after it the host history is complete and the writer re-uploads it whole
  (``upload``).

``verify_hash_ids`` then builds the verify windows of
``engram_host.verify_inputs_from_host`` from the mirror rows and the draft tokens
and hashes them with ``kernels.engram_hash.hash_windows``, all in one device op,
so the HBM layers' staged ids need no device-to-host read. With every Engram
layer in HBM ("all") a verify reads nothing from the host history, so its
queued commits stay queued until the next host writer flushes them.
"""

import functools
import logging
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import torch

from sglang_tpu.models.deepseek_v41.engram_host import _MM_PAD_SHIFT_VALUE
from sglang_tpu.models.deepseek_v41.kernels.engram_hash import (
    hash_tables,
    hash_windows,
)

logger = logging.getLogger(__name__)


def commit_history_rows(
    rows: jax.Array,
    verify_ids: jax.Array,
    req: jax.Array,
    commit_lens: jax.Array,
    *,
    pad_row: int,
    mm_pad_shift: int,
) -> jax.Array:
    """``engram_host.commit_engram_history`` on int32 [R, n - 1] ``rows``, returning
    the new rows. Rows written twice keep the last write, as the host's index_put."""
    n1 = rows.shape[1]
    clamped = jnp.minimum(verify_ids, mm_pad_shift).astype(jnp.int32)
    window = jnp.concatenate([jnp.take(rows, req, axis=0), clamped], axis=1)
    cols = jnp.maximum(commit_lens, 0)[:, None] + jnp.arange(n1, dtype=jnp.int32)
    values = jnp.take_along_axis(window, cols, axis=1)
    targets = jnp.where(commit_lens > 0, req, pad_row)
    order = jnp.arange(targets.shape[0])
    overwritten = (
        (targets[None, :] == targets[:, None]) & (order[None, :] > order[:, None])
    ).any(axis=1)
    # Out of range: dropped by the scatter.
    targets = jnp.where(overwritten, rows.shape[0], targets)
    return rows.at[targets].set(values, mode="drop")


def verify_hash_ids(
    token_map: jax.Array,
    limbs: jax.Array,
    primes: jax.Array,
    offsets: jax.Array,
    rows: jax.Array,
    req: jax.Array,
    input_ids: jax.Array,
    positions: jax.Array,
    *,
    pad_id: int,
    image_token_id: int | None,
    mm_pad_shift: int,
) -> jax.Array:
    """INT32 [L, T * C] hash ids of the L Engram layers the tables are sliced to,
    for an equal-block verify: T = bs * block draft tokens of the ``req`` [bs] slots."""
    bs = req.shape[0]
    count = input_ids.shape[0]
    block = count // bs
    n1 = rows.shape[1]
    window = jnp.concatenate(
        [jnp.take(rows, req, axis=0), input_ids.reshape(bs, block)], axis=1
    )
    # Token j's s-th predecessor, as verify_inputs_from_host.
    cols = n1 + np.arange(block)[:, None] - np.arange(n1 + 1)[None, :]
    tokens = window[:, cols].reshape(count, n1 + 1)
    hashed = hash_windows(
        token_map,
        limbs,
        primes,
        offsets,
        tokens,
        positions,
        pad_id=pad_id,
        image_token_id=image_token_id,
        mm_pad_shift=mm_pad_shift,
    )
    # [T, L, C] -> one contiguous row per layer, each that layer's staged words.
    return hashed.transpose(1, 0, 2).reshape(hashed.shape[1], -1)


def _cpu_op(fn: Callable) -> Callable:
    """``fn`` jitted on JAX's CPU backend, called on CPU torch tensors (any
    pytree of outputs)."""
    jitted = jax.jit(fn)

    def call(*tensors: torch.Tensor):
        out = jitted(*(t.numpy() for t in tensors))
        return jax.tree.map(lambda x: torch.from_numpy(np.array(x)), out)

    return call


# One op pair per process and config; never evicted, since a rebuilt op would
# re-register the same op name while serving.
@functools.cache
def _tpu_ops(
    *, pad_row: int, pad_id: int, image_token_id: int | None
) -> tuple[Callable, Callable]:
    """Torch ops (rank-local, no mesh) of the commit and the verify hash."""
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _commit(
        rows: jax.Array, verify_ids: jax.Array, req: jax.Array, commit_lens: jax.Array
    ) -> jax.Array:
        return commit_history_rows(
            rows,
            verify_ids,
            req,
            commit_lens,
            pad_row=pad_row,
            mm_pad_shift=_MM_PAD_SHIFT_VALUE,
        )

    def _hash(
        token_map: jax.Array,
        limbs: jax.Array,
        primes: jax.Array,
        offsets: jax.Array,
        rows: jax.Array,
        req: jax.Array,
        input_ids: jax.Array,
        positions: jax.Array,
    ) -> jax.Array:
        return verify_hash_ids(
            token_map,
            limbs,
            primes,
            offsets,
            rows,
            req,
            input_ids,
            positions,
            pad_id=pad_id,
            image_token_id=image_token_id,
            mm_pad_shift=_MM_PAD_SHIFT_VALUE,
        )

    image = "none" if image_token_id is None else image_token_id
    commit = cpu_export_jax_op(
        f"sglang_tpu_pallas::dsv41_engram_history_commit_p{pad_row}", _commit
    )
    hash_op = cpu_export_jax_op(
        f"sglang_tpu_pallas::dsv41_engram_verify_hash_pad{pad_id}_img{image}", _hash
    )
    return commit, hash_op


class EngramHistoryMirror:
    """Device int32 copy of ``EngramHasher.history`` (pad row included) and the
    HBM layers' device hash tables."""

    def __init__(
        self,
        history: torch.Tensor,
        *,
        tables: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        layers: tuple[int, ...],
        pad_row: int,
        pad_id: int,
        image_token_id: int | None,
        device: torch.device | str,
    ) -> None:
        self.device = torch.device(device)
        self.layers = tuple(layers)
        token_map, limbs, primes, offsets = tables
        # The layers' rows; hash_windows reads the layer axis.
        rows = list(self.layers)
        self._tables = tuple(
            torch.from_numpy(np.ascontiguousarray(t)).to(self.device)
            for t in (token_map, limbs[rows], primes[rows], offsets[rows])
        )
        if self.device.type == "cpu":
            self._commit_op = _cpu_op(
                functools.partial(
                    commit_history_rows,
                    pad_row=pad_row,
                    mm_pad_shift=_MM_PAD_SHIFT_VALUE,
                )
            )
            self._hash_op = _cpu_op(
                functools.partial(
                    verify_hash_ids,
                    pad_id=pad_id,
                    image_token_id=image_token_id,
                    mm_pad_shift=_MM_PAD_SHIFT_VALUE,
                )
            )
        else:
            self._commit_op, self._hash_op = _tpu_ops(
                pad_row=pad_row, pad_id=pad_id, image_token_id=image_token_id
            )
        self.rows = torch.empty(0)
        self.upload(history)

    def _int32(self, t: torch.Tensor) -> torch.Tensor:
        return t.to(device=self.device, dtype=torch.int32)

    def upload(self, history: torch.Tensor) -> None:
        """Replace the mirror with the host history; only valid with no verify
        commit queued (every host writer flushes the queue first)."""
        # A copy even on CPU: the mirror must never alias the host history.
        self.rows = history.to(device=self.device, dtype=torch.int32, copy=True)

    def commit(
        self,
        *,
        verify_ids_2d: torch.Tensor,
        req_pool_indices: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Apply a verify's history commit on the device, queued behind its producer."""
        if req_pool_indices.numel() == 0 or self.rows.shape[1] == 0:
            return
        self.rows = self._commit_op(
            self.rows,
            self._int32(verify_ids_2d),
            self._int32(req_pool_indices),
            self._int32(commit_lens),
        )

    def verify_hash_ids(
        self,
        *,
        input_ids: torch.Tensor,
        req_pool_indices: torch.Tensor,
        positions: torch.Tensor,
    ) -> dict[int, torch.Tensor]:
        """``{layer: int32 [bs * block * C] verify hash ids}`` of every mirrored
        layer, on the device, from one op."""
        ids = self._hash_op(
            *self._tables,
            self.rows,
            self._int32(req_pool_indices),
            self._int32(input_ids),
            self._int32(positions),
        )
        return dict(zip(self.layers, ids.unbind(0), strict=True))


def create_history_mirror(
    hasher, *, layers: tuple[int, ...], device: torch.device | str
) -> EngramHistoryMirror:
    """The mirror of ``hasher``'s host history (its queued commits applied) and
    the device hash tables of Engram hash indices ``layers``."""
    if hasher.history is None:
        raise ValueError("The Engram history mirror needs EngramHasher.init_history")
    tables = hash_tables(
        token_map=hasher.token_map.detach().cpu().numpy(),
        multipliers=hasher.multipliers.detach().cpu().numpy(),
        primes=hasher.primes.detach().cpu().numpy(),
        offsets=hasher.offsets.detach().cpu().numpy(),
        pad_id=hasher.pad_id,
    )
    logger.info(
        "DSV4.1 Engram device hash: layers=%s, history mirror of %d rows",
        layers,
        hasher.history.shape[0],
    )
    return EngramHistoryMirror(
        hasher.history,
        tables=tables,
        layers=layers,
        pad_row=hasher.pad_row,
        pad_id=hasher.pad_id,
        image_token_id=hasher.image_token_id,
        device=device,
    )
