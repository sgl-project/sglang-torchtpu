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
Nothing is read back, hashed, packed or uploaded on the host. With
SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED, a verify's int32 casts and hash op run
as one compiled program per verify bucket; with
SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY that same function is traced into the
verify forward's own program instead (stage_in_verify).

Padding is marked as ``EngramHasher.forward`` marks it: a token whose
``out_cache_loc`` is 0 (graph padding, an idle DP rank's dummy rows) hashes to
-1, the HBM lookup's padding id (as ``fill_hash_rows``), and its request
commits to the pad row only. The ids equal ``engram_host.hash_on_host``'s.
"""

import contextlib
import functools
import logging
import weakref
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import torch

from sglang.srt.compilation.compiled_op import compiled_op
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.fused_eager import fused_eager_ops, submit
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


def mixed_hash_ids(
    token_map: jax.Array,
    limbs: jax.Array,
    primes: jax.Array,
    offsets: jax.Array,
    history: jax.Array,
    prompt_windows: jax.Array,
    prompt_rows: jax.Array,
    verify_req: jax.Array,
    verify_tokens: jax.Array,
    verify_lens: jax.Array,
    positions: jax.Array,
    out_loc: jax.Array,
    *,
    pad_id: int,
    image_token_id: int | None,
    mm_pad_shift: int,
) -> jax.Array:
    """INT32 [L, T * C] hash ids of a fused MIXED forward laid out as [prompt rows
    | verify rows | padding] (SGLANG_TPU_DSV41_ENGRAM_DEVICE_HISTORY_MIXED), -1 for
    padding; commits nothing.

    Prompt rows (the first ``prompt_rows[0]``) hash their host token windows
    ``prompt_windows`` [T, n] (newest first; rows past the prompt are ignored).
    Verify request k's run is ``verify_tokens[k * R : k * R + verify_lens[k]]``
    ([pbs * R], pbs >= 1; padded requests have length 0), hashed against
    ``history[verify_req[k]]``, the history before this forward, at forward rows
    ``prompt_rows[0] + k * R`` while those exist (as stage_mixed: prompt hashes,
    then verify hashes, without the verify rows committing)."""
    count = positions.shape[0]
    pbs = verify_req.shape[0]
    block = verify_tokens.shape[0] // pbs
    start = prompt_rows[0]
    vtokens, _, vinside = batch_windows(
        jnp.take(history, verify_req, axis=0),
        verify_tokens,
        jnp.arange(pbs, dtype=jnp.int32) * block,
        verify_lens,
    )
    # Forward row t holds verify row t - start (only live verify requests have
    # rows: the token bucket's padding follows them, so index logically rather
    # than placing a pbs * R block).
    t = jnp.arange(count, dtype=jnp.int32)
    is_prompt = t < start
    v = t - start
    in_verify = (v >= 0) & (v < pbs * block)
    vi = jnp.clip(v, 0, pbs * block - 1)
    tokens = jnp.where(
        is_prompt[:, None],
        prompt_windows,
        jnp.where(in_verify[:, None], jnp.take(vtokens, vi, axis=0), 0),
    )
    live = (is_prompt | (in_verify & jnp.take(vinside, vi))) & (out_loc != 0)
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
    return _layer_words(hashed)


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

    def _mixed(
        token_map: jax.Array,
        limbs: jax.Array,
        primes: jax.Array,
        offsets: jax.Array,
        history: jax.Array,
        prompt_windows: jax.Array,
        prompt_rows: jax.Array,
        verify_req: jax.Array,
        verify_tokens: jax.Array,
        verify_lens: jax.Array,
        positions: jax.Array,
        out_loc: jax.Array,
    ) -> jax.Array:
        return mixed_hash_ids(
            token_map,
            limbs,
            primes,
            offsets,
            history,
            prompt_windows,
            prompt_rows,
            verify_req,
            verify_tokens,
            verify_lens,
            positions,
            out_loc,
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
            ("mixed", _mixed),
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
        "mixed": _cpu_op(functools.partial(mixed_hash_ids, **hash_static)),
        "commit": _cpu_op(
            functools.partial(
                commit_history_rows, pad_row=pad_row, mm_pad_shift=_MM_PAD_SHIFT_VALUE
            )
        ),
        "write": _cpu_op(write_history_rows),
    }


def _device_key(device) -> tuple[str, int]:
    """(type, index) of a device or device string; no index means index 0."""
    kind, _, index = str(device).partition(":")
    return kind, int(index or 0)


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
        # Verify rows per request of fused MIXED forwards, set by warm_mixed
        # (SGLANG_TPU_DSV41_ENGRAM_DEVICE_HISTORY_MIXED); None when not served.
        self._mixed_block: int | None = None
        self._async_upload = tpu_envs.SGLANG_TPU_DSV41_ENGRAM_ASYNC_UPLOAD.get()
        self._fused_casts = tpu_envs.SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS.get()
        # SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED: a verify's casts and hash as one
        # compiled program; None when off.
        # SGLANG_TPU_DSV41_ENGRAM_STAGE_LAYER_OUTPUTS: the program returns each
        # layer's words as its own buffer (no unbind views after it).
        self._verify_program = (
            _verify_stage_program(
                self._ops["verify"],
                _device_key(self.device),
                tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_LAYER_OUTPUTS.get(),
            )
            if tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED.get()
            else None
        )
        # SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY: a verify carries its stage
        # inputs into the verify forward, which hashes them in its own program
        # (stage_in_verify). Process-static; the reason it declines ("" when it
        # serves) is read once at the first verify.
        self._stage_in_verify = tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY.get()
        if self._stage_in_verify and self._verify_program is None:
            raise ValueError(
                "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY traces the compiled verify "
                "stage into the verify forward: it needs "
                "SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED. Set both or unset it."
            )
        self._in_verify_why: str | None = None
        # (batch bucket, token bucket) -> (every stage-input leaf's shape and
        # dtype, the sources' view form), captured at warmup: the verify forward's
        # key is the bucket (_check_in_verify_signature).
        self._in_verify_signatures: dict[tuple[int, int], tuple] = {}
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
    def commit_op(self) -> Callable[..., torch.Tensor]:
        """commit_verify's op on int32 inputs: (history, verify_ids, slots,
        commit_lens) -> new history; relay pad's decode step calls it."""
        return self._ops["commit"]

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
        mixed_rows = getattr(forward_batch, "mixed_host_rows", None)
        if mixed_rows is not None:
            return self._stage_mixed(forward_batch, mixed_rows, num_tokens)
        if (
            self._mixed_block is not None
            and getattr(forward_batch, "mixed_verify", None) is not None
        ):
            # A fused MIXED forward without host rows (its precompile): the
            # "mixed" op on all-padding rows, the same op and view layout as
            # serving, instead of the extend op at shapes serving never uses.
            return self._stage_mixed(
                forward_batch, _empty_mixed_rows(self._mixed_block), num_tokens
            )
        if mode.is_target_verify() and self._verify_program is not None:
            words = self._stage_verify_compiled(input_ids, forward_batch, num_tokens)
            if words is not None:
                if self._verify_program.layer_outputs:
                    # Already one own buffer per layer: no view of a joint output
                    # for the forward's launch to materialize.
                    return words
                return tuple(words.unbind(0))
        req, ids, positions = self._stage_inputs(input_ids, forward_batch)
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

    def stage_in_verify(
        self, input_ids: torch.Tensor, forward_batch
    ) -> "VerifyStageInputs | None":
        """SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY: a TARGET_VERIFY's stage inputs
        (the hash tables, the history, the request slots, token ids and positions,
        the cached runs) for the verify forward to hash in its own program, in
        place of stage()'s separate program; None for stage() to serve.

        Nothing here is chosen per call, and nothing can raise on some ranks
        only: the verify forward is one executable per bucket shared by every
        rank, so a rank leaving it would hang its peers in the verify's
        collectives. The path is decided per process (_in_verify_static_why:
        the same config on every rank) and by mode and token bucket (decode,
        extend, mixed and empty forwards keep stage()). Each bucket's stage-input
        signature is captured at warmup; the asserts below cannot fire on a
        served verify (see each)."""
        if not self._stage_in_verify:
            return None
        mode = forward_batch.forward_mode
        num_tokens = int(input_ids.shape[0])
        if not mode.is_target_verify():
            name = getattr(mode, "name", "other").lower()
            _log_in_verify(False, f"mode_{name}", num_tokens)
            return None
        if not hbm_serves(num_tokens):
            return None  # stage() raises (a startup check, check_device_history)
        bs = int(forward_batch.req_pool_indices.shape[0])
        why = self._in_verify_static_why() or ("empty" if num_tokens == 0 else "")
        if why:
            _log_in_verify(False, why, num_tokens, bs)
            return None
        # Unreachable once the process is engaged: ragged layouts come only from
        # a non-static SGLANG_RAGGED_VERIFY_MODE and mixed attributes only from a
        # mixed-verify server (both decline above); a TARGET_VERIFY ForwardBatch
        # never carries them otherwise (base_spec_worker sets them on the fused
        # MIXED forward only).
        assert (
            getattr(forward_batch, "ragged_verify_layout", None) is None
            and getattr(forward_batch, "mixed_host_rows", None) is None
            and getattr(forward_batch, "mixed_verify", None) is None
        ), "a ragged or mixed TARGET_VERIFY reached the in-verify Engram stage"
        sources = (forward_batch.req_pool_indices, input_ids, forward_batch.positions)
        # Unreachable: the three sources are the verify forward's own graph inputs
        # (direct_compile takes TPU tensors only), on the history's device.
        want = _device_key(self.device)
        assert all(_device_key(t.device) == want for t in sources), (
            f"a verify source is off {self.device}: {[str(t.device) for t in sources]}"
        )
        starts, lens = self._verify_runs(forward_batch, num_tokens)
        inputs = VerifyStageInputs(
            self._verify_program, (*self._tables, self.history, *sources, starts, lens)
        )
        self._check_in_verify_signature((bs, num_tokens), inputs, sources)
        _log_in_verify(True, "", num_tokens, bs)
        return inputs

    def _check_in_verify_signature(
        self, bucket: tuple[int, int], inputs: "VerifyStageInputs", sources
    ) -> None:
        """Capture each bucket's stage-input signature (every leaf's shape and
        dtype) at warmup, before serving froze compilation, and hold served
        verifies to it.

        The verify key is the bucket, so a leaf of another shape or dtype would
        bind to an executable traced for the warmup's. It cannot happen: the
        shapes are the bucket's (history and tables fixed per process, starts and
        lens cached per bucket), and the dtypes are int64 on both sides (warmup:
        _DummyForwardBatchFields.default; serving: ScheduleBatch
        req_pool_indices, the verify tokens of the int64 bonus and draft tokens,
        select_verify_rows' positions over the int64 padded seq_lens; an idle
        rank's _device_zeros), int32 / the table dtypes for the cached leaves.

        Views: the carried inputs are opaque to lift_views (metadata_pack), so a
        view source changes no structure; the forward binds it as it binds its
        own copy of that source. A view form other than the warmup's is logged
        (a TorchTPU view materialization), never raised."""
        signature = _stage_specialization_key(*inputs.tensors)
        views = tuple(not _owns_storage(t) for t in sources)
        warmed = self._in_verify_signatures.get(bucket)
        if warmed is None:
            if not _serving_frozen():
                self._in_verify_signatures[bucket] = (signature, views)
            return
        assert warmed[0] == signature, (
            f"verify bucket {bucket} carried stage inputs {signature}; its "
            f"executable was traced with {warmed[0]}"
        )
        if warmed[1] != views:
            _log_in_verify_views(bucket, warmed[1], views)

    def _in_verify_static_why(self) -> str:
        """Why the in-verify stage declines for this process ("" when it serves):
        read once, at the first verify (the warmup's), from process config only,
        so every bucket and every rank decides alike."""
        why = self._in_verify_why
        if why is None:
            from sglang.srt.speculative.ragged_verify import (
                RaggedVerifyMode,
                read_ragged_verify_mode,
            )

            if not self._verify_program.compiles():
                why = "no_direct_compile"
            elif read_ragged_verify_mode() is not RaggedVerifyMode.STATIC:
                why = "ragged_verify_mode"
            elif _mixed_verify_configured():
                why = "mixed_verify"
            else:
                why = ""
            self._in_verify_why = why
        return why

    def _stage_inputs(
        self, input_ids: torch.Tensor, forward_batch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The forward's request slots, token ids and positions as device int32.
        With SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS and every source already on the
        device, the casts run as one program (a host source uploads, which a
        fused region must not hold)."""
        sources = (forward_batch.req_pool_indices, input_ids, forward_batch.positions)
        with fused_eager_ops(self._fused_casts and self._can_fuse(sources)) as fused:
            req = self._int32(forward_batch.req_pool_indices)
            ids = self._tokens_int32(input_ids)
            positions = self._int32(forward_batch.positions)
        if fused:
            submit((req, ids, positions))
        return req, ids, positions

    def _stage_verify_compiled(
        self, input_ids: torch.Tensor, forward_batch, num_tokens: int
    ) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
        """A verify's hash ids [L, T * C] (with STAGE_LAYER_OUTPUTS, a tuple of L
        [T * C] buffers) from the compiled stage program
        (SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED), or None for the eager path: a
        ragged layout, a source off this device (a compiled op never takes host
        tensors), or, once serving froze compilation, an input signature the
        warmup did not compile: the eager path then serves it without a crash,
        though its eager programs were not warmed with the env on."""
        sources = (forward_batch.req_pool_indices, input_ids, forward_batch.positions)
        if forward_batch.ragged_verify_layout is not None:
            _log_stage_compiled(num_tokens, False, "ragged")
            return None
        want = _device_key(self.device)
        if not all(_device_key(t.device) == want for t in sources):
            _log_stage_compiled(num_tokens, False, "off_device")
            return None
        program = self._verify_program
        if not program.compiles():
            # Off TPU, without --enable-torch-compile or on another tracer: the
            # eager path (with its own FUSED_CASTS rule) is the same work.
            _log_stage_compiled(num_tokens, False, "no_direct_compile")
            return None
        history = self.history
        key = (
            tuple(history.shape),
            *((tuple(t.shape), t.dtype, _is_canonical(t)) for t in sources),
        )
        warm = key not in program.warmed
        if warm and _serving_frozen():
            _log_stage_compiled(num_tokens, False, "unwarmed", key)
            return None
        starts, lens = self._verify_runs(forward_batch, num_tokens)
        _log_stage_compiled(num_tokens, True, "", key, program.layer_outputs)
        # compiled_op's _canonical_tensor: the executable binds the logical buffer.
        canonical = tuple(
            t if is_canonical else t.clone(memory_format=torch.contiguous_format)
            for t, (_, _, is_canonical) in zip(sources, key[1:], strict=True)
        )
        words = program(*self._tables, history, *canonical, starts, lens)
        if warm:
            program.warmed.add(key)
        return words

    def _can_fuse(self, sources) -> bool:
        """Every source already on this TPU device: a cast is then device compute
        only. A host or other-device source would copy inside the region."""
        want = _device_key(self.device)
        return want[0] == "tpu" and all(_device_key(t.device) == want for t in sources)

    def _stage_mixed(
        self, forward_batch, rows, num_tokens: int
    ) -> tuple[torch.Tensor, ...]:
        """A fused MIXED forward (mixed_step.MixedHostRows): the hash ids from the
        "mixed" op, then the prompt requests' history tails through write_rows
        (queued after it, so the verify rows hash the history before them); the
        verify rows commit their accepted tokens later (commit_verify)."""
        from sglang_tpu.models.deepseek_v41 import engram_host

        if rows.prompt_rows or rows.verify_tokens is not None:
            _log_mixed_engagement(num_tokens)
        hasher = self._hasher_ref()
        ngram = int(hasher.multipliers.shape[1])
        n1 = ngram - 1
        prompt_rows = rows.prompt_rows
        windows = np.zeros((num_tokens, ngram), dtype=np.int64)
        commit_slots, commit_rows = [], []
        if prompt_rows:
            inputs = engram_host.capture_inputs(
                list(rows.prompt_reqs),
                [int(s) for s in rows.prompt_starts],
                [int(n) for n in rows.prompt_lengths],
                ngram,
            ).resolve(None)
            assert inputs.tokens.shape[0] == prompt_rows, (
                inputs.tokens.shape,
                prompt_rows,
            )
            windows[:prompt_rows] = inputs.tokens
            # The prompt rows' history commit (HostEngramCoordinator._commit_history):
            # each request's last token's window, oldest first.
            end, shifts = 0, np.arange(n1, dtype=np.int64)
            for slot, length in zip(
                rows.prompt_slots, rows.prompt_lengths, strict=True
            ):
                if int(length) <= 0:
                    continue
                end += int(length)
                last = end - 1
                tail = np.where(
                    inputs.positions[last] >= shifts,
                    np.minimum(inputs.tokens[last, :n1], _MM_PAD_SHIFT_VALUE),
                    0,
                )[::-1]
                commit_slots.append(int(slot))
                commit_rows.append(np.ascontiguousarray(tail))
        windows = np.minimum(windows, _MM_PAD_SHIFT_VALUE)
        block = int(rows.num_verify_rows)
        verify_tokens = rows.verify_tokens
        if verify_tokens is None:
            # A prompt-only rank: one padded verify request, the signature
            # warm_mixed compiles for every token bucket, from a cached device
            # constant (no blocking host copy).
            pbs = 1
            vtokens = self._constant(
                f"mixed_zero_verify_b{block}",
                block,
                lambda n: torch.zeros((n,), dtype=torch.int32),
            )
        else:
            pbs = int(verify_tokens.shape[0]) // block
            vtokens = self._tokens_int32(verify_tokens)
        live = int(rows.verify_slots.shape[0])
        req = torch.full((pbs,), self.pad_row, dtype=torch.int32)
        req[:live] = rows.verify_slots.to(torch.int32)
        lens = torch.zeros((pbs,), dtype=torch.int32)
        lens[:live] = block
        words = self._ops["mixed"](
            *self._tables,
            self.history,
            self._upload_int32(torch.from_numpy(windows)),
            self._upload_int32(torch.tensor([prompt_rows], dtype=torch.int32)),
            self._upload_int32(req),
            vtokens,
            self._upload_int32(lens),
            self._int32(forward_batch.positions),
            self._int32(forward_batch.out_cache_loc),
        )
        if commit_slots:
            # write_rows' padded op, through the non-blocking upload: a blocking
            # host copy here would wait for the queued forward work.
            size = 1 << (len(commit_slots) - 1).bit_length()
            slots = torch.full((size,), self.history.shape[0], dtype=torch.int32)
            slots[: len(commit_slots)] = torch.tensor(commit_slots, dtype=torch.int32)
            tails = torch.zeros((size, n1), dtype=torch.int32)
            tails[: len(commit_slots)] = torch.from_numpy(
                np.stack(commit_rows).astype(np.int32)
            )
            self.history = self._ops["write"](
                self.history, self._upload_int32(slots), self._upload_int32(tails)
            )
        return tuple(words.unbind(0))

    def warm_mixed(self, cases, block: int) -> None:
        """Compile the "mixed" op at every fused MIXED shape ``cases`` [(token
        bucket, ext_cap, verify bucket)] (mixed_step.fused_compile_cases) with all
        rows padding; the op commits nothing, so the history is untouched."""
        n = int(self._hasher_ref().multipliers.shape[1])
        self._mixed_block = int(block)
        # The prompt-only rank's dummy verify tokens, created here (not while serving).
        self._constant(
            f"mixed_zero_verify_b{block}",
            block,
            lambda size: torch.zeros((size,), dtype=torch.int32),
        )
        # A prompt-only rank stages one padded verify request at every token bucket.
        shapes = {(num_tokens, pbs) for num_tokens, _ext_cap, pbs in cases}
        shapes |= {(num_tokens, 1) for num_tokens, _, _ in cases}
        for num_tokens, pbs in sorted(shapes):
            words = self._ops["mixed"](
                *self._tables,
                self.history,
                self._upload_int32(torch.zeros((num_tokens, n), dtype=torch.int32)),
                self._upload_int32(torch.zeros((1,), dtype=torch.int32)),
                self._upload_int32(torch.full((pbs,), self.pad_row, dtype=torch.int32)),
                self._upload_int32(torch.zeros((pbs * block,), dtype=torch.int32)),
                self._upload_int32(torch.zeros((pbs,), dtype=torch.int32)),
                self._upload_int32(torch.zeros((num_tokens,), dtype=torch.int32)),
                self._upload_int32(torch.zeros((num_tokens,), dtype=torch.int32)),
            )
            del words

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

    def commit_accepted(
        self,
        *,
        bonus_tokens: torch.Tensor,
        accept_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """commit_verify of committed_verify_ids(bonus_tokens, accept_tokens), with
        the ids and the op's int32 inputs built as one compiled program
        (SGLANG_TPU_SPEC_COMPILED_TAIL) instead of six eager ones."""
        if req_pool_indices.numel() == 0:
            return
        ids, req, lens = commit_inputs_int32(
            bonus_tokens, accept_tokens, req_pool_indices, commit_lens
        )
        _log_compiled_commit(int(req_pool_indices.shape[0]))
        self.history = self._ops["commit"](self.history, ids, req, lens)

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


@compiled_op()
def commit_inputs_int32(
    bonus_tokens: torch.Tensor,
    accept_tokens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    commit_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The commit op's int32 inputs from a verify's accept outputs: the verify ids
    of block_spec_worker.committed_verify_ids ([pbs, N + 2], the anchor then the
    accepted tokens, -1 padding read as 0), multimodal pad ids clamped as
    _tokens_int32 does, and the slots and commit lengths, all as commit_verify
    builds them eagerly."""
    ids = torch.cat([bonus_tokens.view(-1, 1), accept_tokens.clamp_min(0)], dim=1)
    return (
        ids.clamp_max(_MM_PAD_SHIFT_VALUE).to(torch.int32),
        req_pool_indices.to(torch.int32),
        commit_lens.to(torch.int32),
    )


_COMPILED_COMMIT_LOGGED: set = set()


@functools.cache
def _verify_stage_program(
    verify_op: Callable, device, layer_outputs: bool = False
) -> "_VerifyStageProgram":
    """The compiled verify stage of one "verify" hash op on one device (one per
    process, config and device on TPU, where _tpu_ops is cached), returning the
    joint [L, T * C] words or (``layer_outputs``) one buffer per layer."""
    return _VerifyStageProgram(verify_op, layer_outputs)


class _VerifyStageProgram:
    """A verify's stage as one program: the int32 casts of stage's eager path
    (_int32 / _tokens_int32 of the request slots, token ids and positions) and
    the hash op, traced by direct_compile per input signature.

    direct_compile is called directly rather than through compiled_op: its
    wrapper (signature bind, a tree_map canonicalizing every argument and a
    pytree specialization key) costs about as much host time as the eager casts
    it replaces. The caller passes ten canonical tensors positionally (stage
    canonicalizes the three sources as compiled_op would), and the key is their
    shapes and dtypes. Off TPU or without --enable-torch-compile the function
    runs eagerly, as compiled_op does; on another tracer too (compiled_op would
    use torch.compile there), and stage then keeps its eager path.

    With ``layer_outputs`` (SGLANG_TPU_DSV41_ENGRAM_STAGE_LAYER_OUTPUTS) the
    program returns a tuple of L [T * C] tensors, each layer's row of the words
    copied out inside the program: every output leaf is its own executable
    output, so the forward binds no view (stage's unbind of the joint output
    left one, materialized by an eager as_strided program before the launch).
    The values are the same rows."""

    def __init__(self, verify_op: Callable, layer_outputs: bool = False) -> None:
        def joint_words(
            token_map: torch.Tensor,
            limbs: torch.Tensor,
            primes: torch.Tensor,
            offsets: torch.Tensor,
            history: torch.Tensor,
            req_pool_indices: torch.Tensor,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            starts: torch.Tensor,
            lens: torch.Tensor,
        ) -> torch.Tensor:
            return verify_op(
                token_map,
                limbs,
                primes,
                offsets,
                history,
                req_pool_indices.to(torch.int32),
                input_ids.clamp_max(_MM_PAD_SHIFT_VALUE).to(torch.int32),
                positions.to(torch.int32),
                starts,
                lens,
            )

        def verify_stage_hash_ids(
            token_map: torch.Tensor,
            limbs: torch.Tensor,
            primes: torch.Tensor,
            offsets: torch.Tensor,
            history: torch.Tensor,
            req_pool_indices: torch.Tensor,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            starts: torch.Tensor,
            lens: torch.Tensor,
        ) -> torch.Tensor | tuple[torch.Tensor, ...]:
            words = joint_words(
                token_map,
                limbs,
                primes,
                offsets,
                history,
                req_pool_indices,
                input_ids,
                positions,
                starts,
                lens,
            )
            if layer_outputs:
                return tuple(row.clone() for row in words.unbind(0))
            return words

        # The casts and hash op ([L, T * C] words); traced into the verify forward
        # by SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY (VerifyStageInputs.words).
        self.joint = joint_words
        # The op's qualified custom-op name (cpu_export_jax_op; None for the CPU
        # stand-ins): unique per process and config, the same on every rank.
        self._identity = getattr(verify_op, "name", None)
        self.fn = verify_stage_hash_ids
        self.layer_outputs = bool(layer_outputs)
        self._compiled = None
        # Signatures (history shape; each source's shape, dtype and canonical
        # layout) staged before serving froze compilation.
        self.warmed: set[tuple] = set()

    def __repr__(self) -> str:
        # Rank- and run-independent: VerifyStageInputs carries the program as
        # pytree aux data, which the verify's input treedef string prints. The
        # in-verify trace uses ``joint`` only, so layer_outputs stays out.
        return f"_VerifyStageProgram({self._identity or 'local'})"

    def __eq__(self, other: object) -> bool:
        # Pytree aux equality: the same hash op (on TPU its qualified op name,
        # which repr prints), whichever device or layer_outputs program holds it.
        if not isinstance(other, _VerifyStageProgram):
            return NotImplemented
        if self._identity is None or other._identity is None:
            return self is other
        return self._identity == other._identity

    def __hash__(self) -> int:
        return hash(self._identity) if self._identity is not None else id(self)

    def compiles(self) -> bool:
        """Whether calls run the direct_compile program (else ``fn`` eagerly)."""
        return self._compiled is not None or _direct_compile_active()

    def __call__(self, *args: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if torch.compiler.is_compiling():
            return self.fn(*args)
        compiled = self._compiled
        if compiled is None:
            if not _direct_compile_active():
                return self.fn(*args)
            compiled = self._compiled = _direct_compile()(
                self.fn, specialization_key=_stage_specialization_key
            )
        return compiled(*args)


def _stage_specialization_key(*args: torch.Tensor) -> tuple:
    return tuple((tuple(t.shape), t.dtype) for t in args)


class VerifyStageInputs:
    """A verify's Engram stage inputs carried on the attention metadata
    (``metadata.engram[1]``) into the verify forward's trace, where the
    backend's bind_forward_metadata expands them to the staged words
    (expand_carried_stage): SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY.

    A pytree: the ten tensors are graph inputs (keyed by name), the stage
    program is static aux data (one per process, config and device)."""

    FIELDS = (
        "token_map",
        "limbs",
        "primes",
        "offsets",
        "history",
        "req_pool_indices",
        "input_ids",
        "positions",
        "starts",
        "lens",
    )
    # Each tensor is an attribute of its field's name: a launch reads every
    # traced leaf off the live call by its key path (direct_compile._leaf_getter).
    __slots__ = ("program", *FIELDS)
    # Duck-typed by compile_policy._carrying_engram (no JAX import there).
    carried_whole = True

    def __init__(
        self, program: _VerifyStageProgram, tensors: tuple[torch.Tensor, ...]
    ) -> None:
        assert len(tensors) == len(self.FIELDS), len(tensors)
        self.program = program
        for name, t in zip(self.FIELDS, tensors, strict=True):
            setattr(self, name, t)

    @property
    def tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, name) for name in self.FIELDS)

    def words(self) -> tuple[torch.Tensor, ...]:
        """Each Engram layer's staged words, as stage() returns them: the same
        function as the separate program's, here inside the verify trace (no
        executable boundary, so STAGE_LAYER_OUTPUTS' per-layer copies are moot)."""
        return tuple(self.program.joint(*self.tensors).unbind(0))


def _register_stage_inputs_pytree() -> None:
    def flatten(inputs: VerifyStageInputs):
        children = tuple(
            (jax.tree_util.GetAttrKey(name), t)
            for name, t in zip(VerifyStageInputs.FIELDS, inputs.tensors, strict=True)
        )
        return children, inputs.program

    def unflatten(program, children) -> VerifyStageInputs:
        return VerifyStageInputs(program, tuple(children))

    # Keyed by attribute: direct_compile resolves each leaf of a call by its key
    # path and accepts GetAttr / Dict / Sequence keys only.
    jax.tree_util.register_pytree_with_keys(VerifyStageInputs, flatten, unflatten)


_register_stage_inputs_pytree()


@contextlib.contextmanager
def expand_carried_stage(metadata):
    """While the verify forward traces: ``metadata.engram`` carrying
    VerifyStageInputs holds the staged words instead (engram_host.staged_inputs'
    form), restored after. Anything else is left as is."""
    carried = getattr(metadata, "engram", None)
    if carried is None or not isinstance(carried[1], VerifyStageInputs):
        yield
        return
    metadata.engram = (carried[0], carried[1].words())
    try:
        yield
    finally:
        metadata.engram = carried


def _owns_storage(t: torch.Tensor) -> bool:
    """Not a view, with row-major strides and no offset (_is_canonical)."""
    return t._base is None and _is_canonical(t)


def _mixed_verify_configured() -> bool:
    """Whether this server runs mixed prefill + verify steps (enable_mixed_chunk
    with speculative decoding under DP attention), the only producer of the
    mixed attributes a TARGET_VERIFY must not carry here; process config."""
    from sglang.srt.speculative.mixed_verify import mixed_verify_enabled

    return mixed_verify_enabled()


def _direct_compile_active() -> bool:
    """compiled_op's rule for compiling: on TPU, with --enable-torch-compile and
    the direct tracer (DeepSeek-V4.1's)."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.utils.device import is_tpu

    return (
        is_tpu()
        and envs.SGLANG_ENABLE_TORCH_COMPILE.get()
        and get_exec().graph.tpu_compile_tracer == "direct"
    )


def _direct_compile():
    from sglang_tpu.compilation.direct_compile import direct_compile

    return direct_compile


def _is_canonical(t: torch.Tensor) -> bool:
    """compiled_op's _canonical_tensor rule: no storage offset and row-major
    strides, size-1 dims included (else the source is cloned before the program)."""
    if t.storage_offset() != 0:
        return False
    step = 1
    for size, stride in zip(reversed(t.shape), reversed(t.stride())):
        if stride != step:
            return False
        step *= max(size, 1)
    return True


def _serving_frozen() -> bool:
    """Whether warmup froze compilation (set_stance("fail_on_recompile")), where
    direct_compile raises on a new specialization. set_stance has no public
    getter (as direct_compile reads it)."""
    from torch._dynamo import eval_frame

    return eval_frame._stance.stance == "fail_on_recompile"


_STAGE_COMPILED_LOGGED: set = set()


def _log_stage_compiled(
    rows: int, used: bool, why: str, key=None, layer_outputs: bool = False
) -> None:
    """Once per (rows, used, why, signature, outputs)."""
    entry = (rows, used, why, key, layer_outputs)
    if entry not in _STAGE_COMPILED_LOGGED:
        _STAGE_COMPILED_LOGGED.add(entry)
        log = logger.info if used or why != "unwarmed" else logger.warning
        log(
            "[dsv41] site=engram_stage_compiled rows=%d used=%s%s%s%s",
            rows,
            used,
            f" why={why}" if why else "",
            " outputs=layers" if layer_outputs else "",
            "" if key is None else f" signature={key}",
        )


_IN_VERIFY_LOGGED: set = set()


def _log_in_verify(used: bool, why: str, bucket: int, bs: int | None = None) -> None:
    """Once per (token bucket, batch bucket, used, why)."""
    entry = (bucket, bs, used, why)
    if entry not in _IN_VERIFY_LOGGED:
        _IN_VERIFY_LOGGED.add(entry)
        logger.info(
            "[dsv41] site=engram_stage_in_verify used=%s%s bucket=%d%s",
            used,
            f" why={why}" if why else "",
            bucket,
            "" if bs is None else f" bs={bs}",
        )


_IN_VERIFY_VIEWS_LOGGED: set = set()


def _log_in_verify_views(bucket, warmed, served) -> None:
    """Once per (bucket, view form): a served source's view form differs from
    the warmup's (no structure change; TorchTPU materializes a view argument)."""
    entry = (bucket, served)
    if entry not in _IN_VERIFY_VIEWS_LOGGED:
        _IN_VERIFY_VIEWS_LOGGED.add(entry)
        logger.warning(
            "[dsv41] site=engram_stage_in_verify bucket=%s source views "
            "(req, ids, positions) %s, warmed %s",
            bucket,
            served,
            warmed,
        )


def _empty_mixed_rows(block: int):
    """mixed_step.MixedHostRows-like rows of a fused MIXED forward with no prompt
    and no verify requests: every row hashes to padding."""
    from types import SimpleNamespace

    return SimpleNamespace(
        prompt_reqs=[],
        prompt_starts=[],
        prompt_lengths=[],
        prompt_slots=[],
        prompt_rows=0,
        verify_tokens=None,
        verify_slots=torch.zeros((0,), dtype=torch.int64),
        num_verify_rows=block,
    )


_MIXED_LOGGED: set = set()


def _log_mixed_engagement(rows: int) -> None:
    if rows not in _MIXED_LOGGED:
        _MIXED_LOGGED.add(rows)
        logger.info("[dsv41] site=engram_device_history_mixed rows=%d used=True", rows)


def _log_compiled_commit(rows: int) -> None:
    if rows not in _COMPILED_COMMIT_LOGGED:
        _COMPILED_COMMIT_LOGGED.add(rows)
        logger.info("[dsv41] site=compiled_tail_engram_commit rows=%d used=True", rows)
