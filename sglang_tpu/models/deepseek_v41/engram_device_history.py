# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Engram n-gram history owned by the device
(SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY, with SGLANG_TPU_DSV41_ENGRAM_HBM=all).

``EngramHasher.history`` stays on the device as int32 [num_req_slots + 1, n - 1]
(oldest first, pad row last) and is the only copy. Every forward hashes every
Engram layer on the device, in one op queued before the compiled forward,
from ``history[req_slots]`` (or the scheduler's rows for an extend) and the
step's input ids and positions; the ids are each HBM layer's staged words.
Decode and extend commit their last tokens in the same op; a verify commits
nothing there, and its accepted tokens commit through ``commit_verify`` (the
math of ``engram_host.commit_engram_history``). Rows the scheduler builds from
token ids (prefix hit, retract re-admission, PD prebuilt) enter as inputs:
an extend's as its window rows, a prebuilt batch's through ``write_rows``.
Nothing is read back, hashed, packed or uploaded on the host.

Padding is marked as ``EngramHasher.forward`` marks it: a token whose
``out_cache_loc`` is 0 (graph padding, an idle DP rank's dummy rows) hashes to
-1, the HBM lookup's padding id (as ``fill_hash_rows``), and its request
commits to the pad row only. The ids equal ``engram_host.hash_on_host``'s.
"""

import functools
import logging
import weakref
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import torch

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.host_upload import upload
from sglang_tpu.models.deepseek_v41.engram_host import _MM_PAD_SHIFT_VALUE, hbm_serves
from sglang_tpu.models.deepseek_v41.engram_mirror import _cpu_op, commit_history_rows
from sglang_tpu.models.deepseek_v41.kernels.engram_hash import (
    hash_tables,
    hash_windows,
)

logger = logging.getLogger(__name__)


def batch_windows(
    rows: jax.Array, input_ids: jax.Array, starts: jax.Array, lens: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """(tokens [T, n], column s the s-th predecessor; each token's batch row [T];
    whether a run holds it [T]) of the runs ``[starts, starts + lens)`` [bs] of
    ``input_ids`` [T], whose earlier tokens are the oldest-first ``rows`` [bs, n - 1].
    Runs need not be sorted: padded requests start at 0 with length 0."""
    count = input_ids.shape[0]
    n1 = rows.shape[1]
    t = jnp.arange(count, dtype=jnp.int32)
    inside = (t[:, None] >= starts[None]) & (t[:, None] < (starts + lens)[None])
    row = jnp.argmax(inside, axis=1)
    offset = t - starts[row]
    shifts = jnp.arange(n1 + 1, dtype=jnp.int32)
    # Predecessor s of token t: a batch token when s <= offset, else rows[row,
    # n1 - (s - offset)], as EngramHasher._torch_hash_ids.
    in_batch = jnp.take(input_ids, jnp.maximum(t[:, None] - shifts, 0))
    hist_col = jnp.clip(n1 - (shifts[None] - offset[:, None]), 0, n1 - 1)
    from_hist = jnp.take_along_axis(jnp.take(rows, row, axis=0), hist_col, axis=1)
    tokens = jnp.where(shifts[None] <= offset[:, None], in_batch, from_hist)
    return tokens, row, inside.any(axis=1)


def _layer_words(hashed: jax.Array) -> jax.Array:
    # [T, L, C] -> one contiguous row per layer, each that layer's staged words.
    return hashed.transpose(1, 0, 2).reshape(hashed.shape[1], -1)


def step_hash_ids(
    token_map: jax.Array,
    limbs: jax.Array,
    primes: jax.Array,
    offsets: jax.Array,
    history: jax.Array,
    req: jax.Array,
    rows: jax.Array,
    input_ids: jax.Array,
    positions: jax.Array,
    starts: jax.Array,
    lens: jax.Array,
    out_loc: jax.Array,
    *,
    pad_row: int,
    pad_id: int,
    image_token_id: int | None,
    mm_pad_shift: int,
) -> tuple[jax.Array, jax.Array]:
    """(INT32 [L, T * C] hash ids, -1 for padding; the history with each
    request's last n - 1 tokens committed) of a decode or extend step."""
    tokens, _, inside = batch_windows(rows, input_ids, starts, lens)
    live = inside & (out_loc != 0)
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
    hashed = jnp.where(live[:, None, None], hashed, -1)
    # The host commit (HostEngramCoordinator._commit_history): the last token's
    # window, multimodal ids clamped, zero before the sequence start.
    n1 = history.shape[1]
    last = jnp.clip(starts + lens - 1, 0, input_ids.shape[0] - 1)
    shifts = jnp.arange(n1, dtype=jnp.int32)
    tail = jnp.where(
        positions[last][:, None] >= shifts,
        jnp.minimum(tokens[last, :n1], mm_pad_shift),
        0,
    )[:, ::-1]
    targets = jnp.where((lens > 0) & live[last], req, pad_row)
    return _layer_words(hashed), history.at[targets].set(tail.astype(jnp.int32))


def decode_hash_ids(
    token_map: jax.Array,
    limbs: jax.Array,
    primes: jax.Array,
    offsets: jax.Array,
    history: jax.Array,
    req: jax.Array,
    input_ids: jax.Array,
    positions: jax.Array,
    out_loc: jax.Array,
    **static,
) -> tuple[jax.Array, jax.Array]:
    """``step_hash_ids`` of a decode: one token per request, from its history row."""
    bs = req.shape[0]
    return step_hash_ids(
        token_map,
        limbs,
        primes,
        offsets,
        history,
        req,
        jnp.take(history, req, axis=0),
        input_ids,
        positions,
        jnp.arange(bs, dtype=jnp.int32),
        jnp.ones(bs, dtype=jnp.int32),
        out_loc,
        **static,
    )


def verify_hash_ids(
    token_map: jax.Array,
    limbs: jax.Array,
    primes: jax.Array,
    offsets: jax.Array,
    history: jax.Array,
    req: jax.Array,
    input_ids: jax.Array,
    positions: jax.Array,
    starts: jax.Array,
    lens: jax.Array,
    *,
    pad_id: int,
    image_token_id: int | None,
    mm_pad_shift: int,
) -> jax.Array:
    """INT32 [L, T * C] hash ids of a verify's draft runs; commits nothing."""
    tokens, _, _ = batch_windows(
        jnp.take(history, req, axis=0), input_ids, starts, lens
    )
    return _layer_words(
        hash_windows(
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
    )


def write_history_rows(
    history: jax.Array, slots: jax.Array, rows: jax.Array
) -> jax.Array:
    """``history`` with ``rows`` at ``slots``; out-of-range slots are dropped."""
    return history.at[slots].set(rows, mode="drop")


# One op set per process and config; never evicted, since a rebuilt op would
# re-register the same op name while serving.
@functools.cache
def _tpu_ops(
    *, pad_row: int, pad_id: int, image_token_id: int | None
) -> dict[str, Callable]:
    """Torch ops (rank-local, no mesh) of the step hashes, the verify commit and
    the row write."""
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    hash_static = dict(
        pad_id=pad_id, image_token_id=image_token_id, mm_pad_shift=_MM_PAD_SHIFT_VALUE
    )

    def _decode(
        token_map: jax.Array,
        limbs: jax.Array,
        primes: jax.Array,
        offsets: jax.Array,
        history: jax.Array,
        req: jax.Array,
        input_ids: jax.Array,
        positions: jax.Array,
        out_loc: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return decode_hash_ids(
            token_map,
            limbs,
            primes,
            offsets,
            history,
            req,
            input_ids,
            positions,
            out_loc,
            pad_row=pad_row,
            **hash_static,
        )

    def _extend(
        token_map: jax.Array,
        limbs: jax.Array,
        primes: jax.Array,
        offsets: jax.Array,
        history: jax.Array,
        req: jax.Array,
        rows: jax.Array,
        input_ids: jax.Array,
        positions: jax.Array,
        starts: jax.Array,
        lens: jax.Array,
        out_loc: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return step_hash_ids(
            token_map,
            limbs,
            primes,
            offsets,
            history,
            req,
            rows,
            input_ids,
            positions,
            starts,
            lens,
            out_loc,
            pad_row=pad_row,
            **hash_static,
        )

    def _verify(
        token_map: jax.Array,
        limbs: jax.Array,
        primes: jax.Array,
        offsets: jax.Array,
        history: jax.Array,
        req: jax.Array,
        input_ids: jax.Array,
        positions: jax.Array,
        starts: jax.Array,
        lens: jax.Array,
    ) -> jax.Array:
        return verify_hash_ids(
            token_map,
            limbs,
            primes,
            offsets,
            history,
            req,
            input_ids,
            positions,
            starts,
            lens,
            **hash_static,
        )

    def _commit(
        history: jax.Array,
        verify_ids: jax.Array,
        req: jax.Array,
        commit_lens: jax.Array,
    ) -> jax.Array:
        return commit_history_rows(
            history,
            verify_ids,
            req,
            commit_lens,
            pad_row=pad_row,
            mm_pad_shift=_MM_PAD_SHIFT_VALUE,
        )

    def _write(history: jax.Array, slots: jax.Array, rows: jax.Array) -> jax.Array:
        return write_history_rows(history, slots, rows)

    image = "none" if image_token_id is None else image_token_id
    suffix = f"p{pad_row}_pad{pad_id}_img{image}"
    return {
        name: cpu_export_jax_op(
            f"sglang_tpu_pallas::dsv41_engram_dh_{name}_{suffix}", fn
        )
        for name, fn in (
            ("decode", _decode),
            ("extend", _extend),
            ("verify", _verify),
            ("commit", _commit),
            ("write", _write),
        )
    }


def _cpu_ops(*, pad_row: int, pad_id: int, image_token_id: int | None):
    hash_static = dict(
        pad_id=pad_id, image_token_id=image_token_id, mm_pad_shift=_MM_PAD_SHIFT_VALUE
    )
    return {
        "decode": _cpu_op(
            functools.partial(decode_hash_ids, pad_row=pad_row, **hash_static)
        ),
        "extend": _cpu_op(
            functools.partial(step_hash_ids, pad_row=pad_row, **hash_static)
        ),
        "verify": _cpu_op(functools.partial(verify_hash_ids, **hash_static)),
        "commit": _cpu_op(
            functools.partial(
                commit_history_rows, pad_row=pad_row, mm_pad_shift=_MM_PAD_SHIFT_VALUE
            )
        ),
        "write": _cpu_op(write_history_rows),
    }


class EngramDeviceHistory:
    """Owner of the device ``hasher.history`` and the device hash tables of
    every Engram layer."""

    def __init__(self, hasher, *, device: torch.device | str) -> None:
        if hasher.history is None:
            raise ValueError(
                "The device Engram history needs EngramHasher.init_history"
            )
        # Weak: the registry (engram_host._DEVICE_HISTORIES) is keyed weakly by the hasher.
        self._hasher_ref = weakref.ref(hasher)
        self.device = torch.device(device)
        tables = hash_tables(
            token_map=hasher.token_map.detach().cpu().numpy(),
            multipliers=hasher.multipliers.detach().cpu().numpy(),
            primes=hasher.primes.detach().cpu().numpy(),
            offsets=hasher.offsets.detach().cpu().numpy(),
            pad_id=hasher.pad_id,
        )
        self._tables = tuple(
            torch.from_numpy(np.ascontiguousarray(t)).to(self.device) for t in tables
        )
        self.num_layers, self.num_cols = (int(n) for n in tables[3].shape)
        self.pad_row = hasher.pad_row
        static = dict(
            pad_row=hasher.pad_row,
            pad_id=hasher.pad_id,
            image_token_id=hasher.image_token_id,
        )
        self._ops = (
            _cpu_ops(**static) if self.device.type == "cpu" else _tpu_ops(**static)
        )
        # Device constants, by (name, shape).
        self._constants: dict[tuple, torch.Tensor] = {}
        self._async_upload = tpu_envs.SGLANG_TPU_DSV41_ENGRAM_ASYNC_UPLOAD.get()
        self._async_upload_logged = False
        hasher.history = hasher.history.to(
            device=self.device, dtype=torch.int32, copy=True
        )
        # Where core's _prepare_engram_history builds scheduler rows on the host
        # (tpu_dsv41_flush_engram_before_prebuilt): the hasher with a host history.
        self.host_rows_hasher = _HostRowsHasher(hasher)
        self._warm_write_rows()
        logger.info(
            "DSV4.1 Engram device history: %d rows, %d layers hashed on the device",
            hasher.history.shape[0],
            self.num_layers,
        )

    @property
    def history(self) -> torch.Tensor:
        """The device ``hasher.history``; every op rebinds it to its result."""
        return self._hasher_ref().history

    @history.setter
    def history(self, value: torch.Tensor) -> None:
        self._hasher_ref().history = value

    def _int32(self, t: torch.Tensor) -> torch.Tensor:
        if t.is_cpu and self._async_upload:
            # A host tensor (an extend's scheduler rows are built on the host
            # stand-in): a blocking cpu.to(tpu) waits for every queued program,
            # i.e. the in-flight verify. Cast on the host, then queue the copy.
            return self._upload_int32(t)
        return t.to(device=self.device, dtype=torch.int32)

    def _upload_int32(self, t: torch.Tensor) -> torch.Tensor:
        return upload(
            t.to(dtype=torch.int32, memory_format=torch.contiguous_format),
            self.device,
        )

    def _tokens_int32(self, t: torch.Tensor) -> torch.Tensor:
        """Token ids as int32, multimodal pad ids clamped to MM_PAD_SHIFT_VALUE
        first: they carry up to 62 hash bits, and narrowing them unclamped would
        turn them into ordinary-looking vocabulary ids (as the host path clamps)."""
        return self._int32(t.clamp_max(_MM_PAD_SHIFT_VALUE))

    def _constant(self, name: str, size: int, fill) -> torch.Tensor:
        key = (name, size)
        cached = self._constants.get(key)
        if cached is None:
            if self._async_upload:
                cached = self._upload_int32(fill(size))
            else:
                cached = fill(size).to(device=self.device, dtype=torch.int32)
            self._constants[key] = cached
        return cached

    def _padding_words(self, num_tokens: int) -> tuple[torch.Tensor, ...]:
        words = self._constant(
            "padding",
            num_tokens * self.num_cols,
            lambda n: torch.full((n,), -1, dtype=torch.int32),
        )
        return (words,) * self.num_layers

    def stage(self, input_ids: torch.Tensor, forward_batch) -> tuple[torch.Tensor, ...]:
        """Each Engram layer's staged int32 hash ids [T * C] for this forward,
        by hash index, queued on the device; decode and extend also commit."""
        mode = forward_batch.forward_mode
        num_tokens = int(input_ids.shape[0])
        if not hbm_serves(num_tokens):
            # staged_lookup would read these hash ids as packed host rows.
            raise RuntimeError(
                f"Engram device history staged a {num_tokens}-token forward above "
                "SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS; every bucket must be "
                "served from HBM (engram_hbm.check_device_history)"
            )
        if num_tokens == 0 or mode.is_idle():
            return self._padding_words(num_tokens)
        req = self._int32(forward_batch.req_pool_indices)
        ids = self._tokens_int32(input_ids)
        positions = self._int32(forward_batch.positions)
        if mode.is_target_verify():
            starts, lens = self._verify_runs(forward_batch, num_tokens)
            words = self._ops["verify"](
                *self._tables, self.history, req, ids, positions, starts, lens
            )
            return tuple(words.unbind(0))
        out_loc = self._int32(forward_batch.out_cache_loc)
        if mode.is_decode():
            assert num_tokens == req.shape[0], (
                f"engram decode expects one token per request, got {num_tokens} "
                f"tokens for {req.shape[0]} requests"
            )
            words, history = self._ops["decode"](
                *self._tables, self.history, req, ids, positions, out_loc
            )
        else:
            assert mode.is_extend(), (
                f"engram serves extend, target-verify and decode, not {mode}"
            )
            words, history = self._ops["extend"](
                *self._tables,
                self.history,
                req,
                self._extend_rows(forward_batch.engram_history, req),
                ids,
                positions,
                self._int32(forward_batch.extend_start_loc),
                self._int32(forward_batch.extend_seq_lens),
                out_loc,
            )
        self.history = history
        return tuple(words.unbind(0))

    def _verify_runs(
        self, forward_batch, num_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        layout = forward_batch.ragged_verify_layout
        if layout is not None:
            indptr = self._int32(layout.qo_indptr_device)
            return indptr[:-1], indptr[1:] - indptr[:-1]
        bs = int(forward_batch.req_pool_indices.shape[0])
        block = int(forward_batch.spec_info.draft_token_num)
        assert num_tokens == bs * block, (
            "engram target-verify expects one equal block per request, got "
            f"{num_tokens} tokens for {bs} requests of {block}"
        )
        starts = self._constant(
            f"verify_starts_b{block}",
            bs,
            lambda n: torch.arange(n, dtype=torch.int32) * block,
        )
        lens = self._constant(
            f"verify_lens_b{block}",
            bs,
            lambda n: torch.full((n,), block, dtype=torch.int32),
        )
        return starts, lens

    def _extend_rows(
        self, rows: torch.Tensor | None, req: torch.Tensor
    ) -> torch.Tensor:
        """An extend's oldest-first predecessor rows [bs, n - 1]: the scheduler's
        (covering the live requests only; padded requests take zero rows), else
        the history's (a warmup or dummy extend)."""
        if rows is None:
            return self.history.index_select(0, req)
        missing = req.shape[0] - rows.shape[0]
        if missing > 0:
            # Padded on the host when the rows are there, so the upload has the
            # bucket's shape.
            rows = torch.cat([rows, rows.new_zeros(missing, rows.shape[1])])
        if rows.is_cpu and self._async_upload and not self._async_upload_logged:
            # Here, not in _int32: the init row-write warmup uploads host rows too.
            self._async_upload_logged = True
            logger.info(
                "SGLANG_TPU_DSV41_ENGRAM_ASYNC_UPLOAD engagement: host rows "
                "%s queued without waiting",
                tuple(rows.shape),
            )
        return self._tokens_int32(rows)

    def commit_verify(
        self,
        *,
        verify_ids_2d: torch.Tensor,
        req_pool_indices: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """A verify's commit (anchor + accepted drafts), queued behind its producer;
        rows with commit_lens 0 write the pad row."""
        if req_pool_indices.numel() == 0:
            return
        self.history = self._ops["commit"](
            self.history,
            self._tokens_int32(verify_ids_2d),
            self._int32(req_pool_indices),
            self._int32(commit_lens),
        )

    def write_rows(self, slots: list[int], rows: torch.Tensor) -> None:
        """Write host rows [len(slots), n - 1] at ``slots``, padded to a power of
        two (dropped writes) so the op compiles per power of two only."""
        if not slots:
            return
        size = 1 << (len(slots) - 1).bit_length()
        drop = self.history.shape[0]
        padded_slots = torch.full((size,), drop, dtype=torch.int32)
        padded_slots[: len(slots)] = torch.tensor(slots, dtype=torch.int32)
        padded_rows = torch.zeros((size, rows.shape[1]), dtype=torch.int64)
        padded_rows[: len(slots)] = rows
        self.history = self._ops["write"](
            self.history, self._int32(padded_slots), self._tokens_int32(padded_rows)
        )

    def _warm_write_rows(self) -> None:
        """Compile write_rows at every power-of-two admission size up to the
        request slots, with every destination dropped (out of range), so a PD
        prebuilt admission compiles nothing while serving."""
        drop = self.history.shape[0]
        n1 = self.history.shape[1]
        size = 1
        while True:
            self.history = self._ops["write"](
                self.history,
                self._int32(torch.full((size,), drop, dtype=torch.int32)),
                self._tokens_int32(torch.zeros((size, n1), dtype=torch.int64)),
            )
            if size >= self.pad_row:
                return
            size *= 2


class _HostRowsHasher:
    """What core's NgramEmbeddingManager._prepare_engram_history reads of the
    hasher, with a host scratch history, so the rows it builds stay on the host."""

    def __init__(self, hasher) -> None:
        self.max_ngram_size = hasher.max_ngram_size
        # Unbound, so the stand-in holds no reference to the hasher; history_row
        # reads max_ngram_size only.
        self.history_row = functools.partial(type(hasher).history_row, self)
        self.history = torch.zeros(hasher.history.shape, dtype=torch.int32)
