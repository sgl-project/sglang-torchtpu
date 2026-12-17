# SPDX-License-Identifier: Apache-2.0
"""Decoder SWA bounded replay (CED prefill) on the DeepSeek-V4.1 TPU backend.

Under ``--enable-decoder-swa-bounded-replay`` a pure extend runs the layers past
the last kv_source layer (core ``late_layer_start``) only on each request's
decoder rows (``plan_decoder_rows``), with their SWA window floored at the
request's replay start. Those layers keep no state but that window: the
compressed records, index keys and candidates they read come from the
kv_source / candidate source layers, which still see every row.

Row rule (``SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS``):

- ``chunk`` (default): ``max(end - min(window, extend), floor)``, each extend's
  last window (core ``late_layer_tail_layout``, as GPU SGLang serves it).
- ``prompt``: ``max(fill_len - window, floor)``, the prompt's last window. A
  chunk wholly before it keeps no rows, so the result does not depend on
  chunking (vLLM-TorchTPU's CED rule).

``floor`` is the first row of an extend that restarts the request's SWA window
(a new slot or a retraction; a folded prefix hit starts at its replay start),
else 0. The scheduler (MLP-sync row count, before the fold) and the backend
(after the fold) both use ``plan_decoder_rows``.

The row count is a compiled shape. ``DeepseekV4DecoderTpuCompilePolicy`` picks a
bucket every DP rank shares (``decoder_rows_bucket``: 0, 128, 256, 512 or the
token bucket) from the MLP-sync decoder row counts, so the EP MoE of the decoder
layers runs the same rows on every rank; bucket 0 skips the decoder layers
(``skip_empty_decoder``). The
backend builds a second ``DSV41TPUForwardMetadata`` for those rows (its own
positions, request rows, SWA floor and request-window moves) and the model
switches onto it through ``enter_late_layer_tail`` / ``exit_late_layer_tail``.

Padding rows of the bucket gather a full-batch row the decoder does not keep
and are invalid in the tail metadata: they write no cache, and the scatter
puts them back on that row. The full layout starts zeroed
(``scatter_decoder_rows``), so rows the decoder skipped read as zeros. The
decoder output and the DSpark aux rows go back to the full row layout (core
scatters without DSpark capture; ``scatter_dspark_capture`` with it), so logits
and the spec worker index rows as without replay.
"""

import contextlib
import functools
from typing import List, NamedTuple, Optional, Sequence

import torch

# =============================================================================
# Row plan
# =============================================================================

DECODER_REPLAY_WINDOW = 128
ROW_RULES = ("prompt", "chunk")


def decoder_row_rule() -> str:
    from sglang_tpu.envs import envs as tpu_envs

    rule = tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.get()
    if rule not in ROW_RULES:
        raise ValueError(
            "SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS must be one of "
            f"{ROW_RULES}, got {rule!r}"
        )
    return rule


class DecoderRowPlan(NamedTuple):
    # [bs] absolute position of each request's first decoder row (its SWA floor).
    replay_starts: List[int]
    # [bs] decoder rows of each request: its extend rows at or after replay_start.
    kept: List[int]

    @property
    def num_rows(self) -> int:
        return sum(self.kept)


def plan_decoder_rows(
    *,
    starts: Sequence[int],
    extend_lens: Sequence[int],
    fill_lens: Sequence[int],
    floors: Sequence[int],
    window: int = DECODER_REPLAY_WINDOW,
    rule: Optional[str] = None,
) -> DecoderRowPlan:
    """``starts``: first extend position of each request (after any fold);
    ``extend_lens``: its extend rows; ``fill_lens``: its full fill length (prompt
    plus output ids of a retracted request); ``floors``: its window floor."""
    rule = rule or decoder_row_rule()
    replay_starts, kept = [], []
    for start, n, fill, floor in zip(starts, extend_lens, fill_lens, floors):
        end = start + n
        if rule == "prompt":
            if end > fill:
                raise ValueError(f"extend ends at {end}, past the fill length {fill}")
            replay = max(fill - window, floor, 0)
        else:
            replay = max(end - min(window, n), floor, 0)
        replay_starts.append(replay)
        kept.append(min(n, max(0, end - max(replay, start))))
    return DecoderRowPlan(replay_starts, kept)


def scheduled_decoder_rows(batch, *, folds: bool) -> int:
    """This rank's MLP-sync decoder row count of a scheduled batch: an extend's
    decoder rows, counting the rows the encoder-replay fold will prepend
    (``folds``); a decode batch's rows (a peer's extend turns it into a
    one-row-per-request extend under MAX_LEN padding); else 0."""
    if batch is None:
        return 0
    if getattr(batch, "mixed_verify", None) is not None:
        # Run as halves, the prompt part's extend replays as any extend, and a
        # rank without one runs an idle extend.
        if not batch.forward_mode.is_extend():
            return 0
    if batch.forward_mode.is_decode():
        return batch.batch_size()
    if not batch.forward_mode.is_extend_without_speculative():
        return 0
    return scheduled_decoder_plan(batch, folds=folds).num_rows


def scheduled_decoder_plan(batch, *, folds: bool) -> DecoderRowPlan:
    """``plan_decoder_rows`` of a scheduled extend batch (before the fold)."""
    from sglang.srt.model_executor.encoder_swa_replay import replay_len

    resets = batch.encoder_swa_reset or [False] * len(batch.reqs)
    starts, ext, floors = [], [], []
    for prefix, n, reset in zip(batch.prefix_lens, batch.extend_lens, resets):
        replay = replay_len(prefix) if (folds and reset and prefix) else 0
        starts.append(prefix - replay)
        ext.append(n + replay)
        floors.append(prefix - replay if reset else 0)
    return plan_decoder_rows(
        starts=starts,
        extend_lens=ext,
        fill_lens=fill_lens_or_ends(
            getattr(batch, "decoder_fill_lens", None), starts, ext
        ),
        floors=floors,
    )


def fill_lens_or_ends(fill_lens, starts, extend_lens) -> List[int]:
    """A batch built without fill lengths (an extend converted from decode)
    keeps each extend's last window: its end stands in for the fill length."""
    if fill_lens is not None:
        return list(fill_lens)
    return [s + n for s, n in zip(starts, extend_lens)]


# =============================================================================
# Buckets and tail rows
# =============================================================================

# Decoder row buckets below the token bucket; the token bucket itself is the last.
DECODER_ROW_BUCKETS = (128, 256, 512)


def decoder_rows_bucket(max_rows: int, token_bucket: int) -> int:
    """The smallest shared bucket holding ``max_rows`` decoder rows: 0 when no
    rank keeps a row (every request mid-prompt under the prompt rule; the model
    then skips the decoder layers, ``skip_empty_decoder``), else one of
    DECODER_ROW_BUCKETS below the token bucket, else the token bucket."""
    if max_rows <= 0:
        return 0
    if max_rows > token_bucket:
        raise ValueError(f"{max_rows} decoder rows exceed the {token_bucket} bucket")
    if decoder_tail_capped(token_bucket):
        _check_tail_cap(max_rows, token_bucket)
    for bucket in DECODER_ROW_BUCKETS:
        if max_rows <= bucket < token_bucket:
            return bucket
    return token_bucket


# SGLANG_TPU_DSV41_DECODER_TAIL_CAP: token buckets above the largest decoder
# bucket (512) never run the full-width decoder bucket (decT). The decoder
# layers' gathered candidate K (attention_backend._select_prepared) is ~4.33 MB
# per decoder row: 2.2 GB at dec512, 8.86 GB at decT(2048), 17.7 GB at
# decT(4096), over the SparseCore 16 GiB per-tensor cap. Each request keeps at
# most DECODER_REPLAY_WINDOW decoder rows, so --prefill-max-requests <= 4 holds
# a pure extend to 512 rows.
DECODER_TAIL_CAP_MAX_PREFILL_REQUESTS = 4


def decoder_tail_cap_on() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_DECODER_TAIL_CAP.get())


def decoder_tail_capped(token_bucket: int) -> bool:
    """Whether ``token_bucket`` runs without its decT bucket."""
    return token_bucket > max(DECODER_ROW_BUCKETS) and decoder_tail_cap_on()


def _check_tail_cap(max_rows: int, token_bucket: int) -> None:
    cap = max(DECODER_ROW_BUCKETS)
    if max_rows > cap:
        raise RuntimeError(
            f"DeepSeek-V4.1 decoder replay: {max_rows} decoder rows on the busiest "
            f"rank at token bucket {token_bucket} exceed {cap}, the largest "
            "decoder row bucket under SGLANG_TPU_DSV41_DECODER_TAIL_CAP (no "
            f"full-width decoder bucket above {cap} tokens). Serve with "
            f"--prefill-max-requests <= {DECODER_TAIL_CAP_MAX_PREFILL_REQUESTS} "
            f"(each request keeps <= {DECODER_REPLAY_WINDOW} decoder rows). "
            "Unsetting the gate restores the full-width decoder bucket, whose "
            "candidate gather fails the SparseCore 16 GiB cap at 4096 tokens."
        )


def no_counts_decoder_rows_bucket(token_bucket: int) -> int:
    """The shared decoder bucket of an extend without MLP-sync counts (a dummy
    or warmup extend under DP; the counts are on every rank or none,
    decoder_replay_sync): normally the token bucket, which holds any rank's
    rows. Capped (SGLANG_TPU_DSV41_DECODER_TAIL_CAP), the largest
    DECODER_ROW_BUCKETS bucket: compiled at every capped token bucket and the
    same on every rank. A dummy rank keeps no real decoder row (plan_tail_rows:
    its rows are invalid), a warmup's rows fill the bucket at most, and a real
    rank's rows are <= 512 under the cap (plan_tail_rows raises otherwise).
    Not 0: that skips the decoder layers, dropping any real rank's decoder
    output instead of failing loudly."""
    if decoder_tail_capped(token_bucket):
        return max(DECODER_ROW_BUCKETS)
    return token_bucket


def check_decoder_tail_cap(
    token_buckets: Sequence[int],
    *,
    prefill_max_requests: Optional[int],
    max_decode_rows: Optional[int],
) -> List[int]:
    """Boot check of SGLANG_TPU_DSV41_DECODER_TAIL_CAP; returns the capped token
    buckets. Every way a capped forward can keep decoder rows must stay <= 512:

    - a pure extend: <= DECODER_REPLAY_WINDOW rows per request, so
      ``prefill_max_requests`` (per DP rank, counting a continuing chunked
      request) must be set and <= 4 (a mixed prefill + verify step runs its
      halves as TARGET_VERIFY then a pure extend);
    - a decode batch a peer's extend turns into an extend keeps one row per
      request: ``max_decode_rows`` (None: no such conversion) must be <= 512.
    """
    if not decoder_tail_cap_on():
        return []
    capped = [t for t in token_buckets if decoder_tail_capped(t)]
    if not capped:
        return []
    cap = max(DECODER_ROW_BUCKETS)
    where = (
        f"SGLANG_TPU_DSV41_DECODER_TAIL_CAP with token buckets {capped} "
        f"(> {cap}, no full-width decoder bucket)"
    )
    limit = DECODER_TAIL_CAP_MAX_PREFILL_REQUESTS
    if prefill_max_requests is None or prefill_max_requests > limit:
        raise ValueError(
            f"{where} needs --prefill-max-requests <= {limit} (each request keeps "
            f"<= {DECODER_REPLAY_WINDOW} decoder rows, {cap} rows at most per "
            f"extend), got {prefill_max_requests}"
        )
    if max_decode_rows is not None and max_decode_rows > cap:
        raise ValueError(
            f"{where}: a decode batch of up to {max_decode_rows} requests that a "
            f"peer's extend turns into an extend keeps more than {cap} decoder "
            "rows; lower the largest batch bucket"
        )
    return capped


class TailRows(NamedTuple):
    """Host plan of one forward's decoder rows."""

    # [D] int64 full-batch row of each decoder row. Padding rows read (and core's
    # scatter writes back to) one full-batch row the decoder does not keep, which
    # no reader consumes.
    gather: torch.Tensor
    # [B] int64 decoder rows of each batch row (bucket-padding requests 0).
    counts: torch.Tensor
    # [B] int64 replay start of each request: the decoder SWA floor.
    replay_starts: torch.Tensor
    num_real: int


def _spare_row(real: torch.Tensor, num_tokens: int) -> int:
    """A full-batch row the decoder does not keep (exists whenever padding does:
    the real rows are fewer than the bucket, which is at most the token bucket)."""
    kept = torch.zeros(num_tokens, dtype=torch.bool)
    kept[real] = True
    spare = (~kept).nonzero()
    return int(spare[-1]) if spare.numel() else 0


def plan_tail_rows(
    *,
    fill_lens: Optional[List[int]],
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    valid: torch.Tensor,
    floors: torch.Tensor,
    bucket: Optional[int],
    warmup: bool = False,
) -> TailRows:
    """``query_start_loc`` [B + 1], ``positions`` [T], ``valid`` [T] and
    ``floors`` [B] (the fold's SWA floor) are host tensors of the full batch.
    Only valid rows are decoder rows, so a DP rank materialized as a dummy
    extend runs the decoder on padding rows only. A ``warmup`` dummy compiles
    the bucket's shape with padding rows only."""
    bs = query_start_loc.shape[0] - 1
    num_tokens = positions.shape[0]
    if warmup:
        assert bucket is not None
        return TailRows(
            gather=torch.full((bucket,), num_tokens - 1, dtype=torch.int64),
            counts=torch.zeros(bs, dtype=torch.int64),
            replay_starts=torch.zeros(bs, dtype=torch.int64),
            num_real=0,
        )
    from sglang_tpu.envs import extend_host_fast_enabled

    if extend_host_fast_enabled() and query_start_loc.device.type == "cpu":
        import numpy as np

        qsl_np = query_start_loc.numpy()
        pos_np = positions.numpy()
        valid_np = valid.numpy()
        floors_np = floors.numpy()
        counts_np = qsl_np[1:] - qsl_np[:-1]
        live = [b for b in range(bs) if int(counts_np[b]) > 0]
        starts = [int(pos_np[int(qsl_np[b])]) for b in live]
        ext = [int(counts_np[b]) for b in live]
        fills = fill_lens_or_ends(
            None if fill_lens is None else [fill_lens[b] for b in live], starts, ext
        )
        plan = plan_decoder_rows(
            starts=starts,
            extend_lens=ext,
            fill_lens=fills,
            floors=[int(floors_np[b]) for b in live],
        )
        tail_counts_np = np.zeros(bs, dtype=np.int64)
        replay_starts_np = np.zeros(bs, dtype=np.int64)
        row_parts: List[np.ndarray] = []
        for b, kept, replay in zip(live, plan.kept, plan.replay_starts):
            end = int(qsl_np[b + 1])
            start_r = end - kept
            if kept > 0:
                v_slice = valid_np[start_r:end]
                if v_slice.all():
                    idx_np = np.arange(start_r, end, dtype=np.int64)
                else:
                    idx_np = np.flatnonzero(v_slice).astype(np.int64) + start_r
                row_parts.append(idx_np)
                tail_counts_np[b] = idx_np.shape[0]
            replay_starts_np[b] = replay
        if len(row_parts) == 1:
            real_np = row_parts[0]
        elif row_parts:
            real_np = np.concatenate(row_parts)
        else:
            real_np = np.empty(0, dtype=np.int64)
        num_real = int(real_np.shape[0])
        size = num_real if bucket is None else int(bucket)
        if num_real > size:
            raise RuntimeError(
                f"{num_real} decoder rows on this rank exceed the shared bucket {size}; "
                "the MLP-sync decoder row count disagrees with the attention backend"
            )
        pad = size - num_real
        if pad:
            if num_real == 0:
                spare = num_tokens - 1 if num_tokens > 0 else 0
            elif real_np[-1] < num_tokens - 1:
                spare = num_tokens - 1
            else:
                kept_mask = np.zeros(num_tokens, dtype=bool)
                kept_mask[real_np] = True
                spare_idx = np.flatnonzero(~kept_mask)
                spare = int(spare_idx[-1]) if spare_idx.size else 0
            gather_np = np.empty(size, dtype=np.int64)
            if num_real:
                gather_np[:num_real] = real_np
            gather_np[num_real:] = spare
        else:
            gather_np = real_np
        return TailRows(
            gather=torch.from_numpy(gather_np),
            counts=torch.from_numpy(tail_counts_np),
            replay_starts=torch.from_numpy(replay_starts_np),
            num_real=num_real,
        )
    counts = (query_start_loc[1:] - query_start_loc[:-1]).tolist()
    live = [b for b in range(bs) if counts[b] > 0]
    starts = [int(positions[query_start_loc[b]]) for b in live]
    ext = [counts[b] for b in live]
    fills = fill_lens_or_ends(
        None if fill_lens is None else [fill_lens[b] for b in live], starts, ext
    )
    plan = plan_decoder_rows(
        starts=starts,
        extend_lens=ext,
        fill_lens=fills,
        floors=[int(floors[b]) for b in live],
    )
    rows: List[torch.Tensor] = []
    tail_counts = torch.zeros(bs, dtype=torch.int64)
    replay_starts = torch.zeros(bs, dtype=torch.int64)
    for b, kept, replay in zip(live, plan.kept, plan.replay_starts):
        end = int(query_start_loc[b + 1])
        idx = torch.arange(end - kept, end, dtype=torch.int64)
        idx = idx[valid[idx]]
        rows.append(idx)
        tail_counts[b] = idx.shape[0]
        replay_starts[b] = replay
    real = torch.cat(rows) if rows else torch.zeros(0, dtype=torch.int64)
    num_real = int(real.shape[0])
    size = num_real if bucket is None else int(bucket)
    if num_real > size:
        raise RuntimeError(
            f"{num_real} decoder rows on this rank exceed the shared bucket {size}; "
            "the MLP-sync decoder row count disagrees with the attention backend"
        )
    pad = size - num_real
    spare = _spare_row(real, num_tokens) if pad else 0
    return TailRows(
        gather=torch.cat([real, real.new_full((pad,), spare)]),
        counts=tail_counts,
        replay_starts=replay_starts,
        num_real=num_real,
    )


def tail_gather_flat() -> bool:
    """SGLANG_TPU_DSV41_MHC_TAIL_GATHER_FLAT: gather 3-D tail rows on the flat view."""
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_DSV41_MHC_TAIL_GATHER_FLAT.get()


_LOGGED_TAIL_GATHER_FLAT: set = set()


def _log_tail_gather_flat(rows: int) -> None:
    # Once per row count; skipped under Dynamo (traced side effects), as
    # _log_tail_at_source. The direct tracer runs Python and still logs.
    is_dynamo_compiling = getattr(torch.compiler, "is_dynamo_compiling", None)
    if is_dynamo_compiling is not None and is_dynamo_compiling():
        return
    if rows in _LOGGED_TAIL_GATHER_FLAT:
        return
    _LOGGED_TAIL_GATHER_FLAT.add(rows)
    import logging

    logging.getLogger(__name__).info(
        "[dsv41] site=mhc_tail_gather_flat used=True rows=%d", rows
    )


class DecoderTail:
    """Core ``LateLayerTail`` for the TPU backend: the decoder rows of the full
    batch, padded to their bucket (core's ``_scatter_tail_rows`` brings them back
    through ``token_indices``).

    ``rows`` also serves core's ``tail.rows(input_ids_global)``: under attention
    DP that tensor is the DP-wide gather of the batch's ids, which the MoE
    routing reads one per gathered row. Core takes ``tail.rows(input_ids)`` right
    before it, so the tail re-gathers the DP-wide ids of its own rows (the DP
    buffer is the decoder bucket's by then).
    """

    pad_rows = 0
    cp_metadata = None
    contiguous_start = None
    # Core LateLayerTail fields of CUDA prefill graphs and CP; None keeps
    # core's token_indices path.
    scatter_indices = None
    global_token_indices = None
    real_rows_count = None

    def __init__(
        self, *, gather, positions, num_tokens: int, backend=None, inverse=None
    ):
        self.inverse = inverse
        self.token_indices = gather
        self.positions = positions
        self.num_rows = int(gather.shape[0])
        self._num_tokens = int(num_tokens)
        self._backend = backend
        self._last_ids: Optional[torch.Tensor] = None

    def _is_dp_global(self, t: torch.Tensor) -> bool:
        # Only the DP-wide id gather has another row count than the batch.
        return (
            t.dim() == 1
            and not t.is_floating_point()
            and t.shape[0] != self._num_tokens
        )

    def rows(self, t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if t is None:
            return None
        if self._is_dp_global(t):
            if self._last_ids is None:
                raise RuntimeError("the DP-wide ids came before this rank's ids")
            return self.global_ids(self._last_ids, self._backend.tail_forward_batch)
        index = self.token_indices.to(torch.int64)
        if t.dim() > 2 and tail_gather_flat():
            # The residual [T, 4, D] views a 2-D buffer; gathering the 3-D view
            # copies the whole residual to a 3-D layout first.
            _log_tail_gather_flat(index.shape[0])
            return (
                t.flatten(1).index_select(0, index).view(index.shape[0], *t.shape[1:])
            )
        out = t.index_select(0, index)
        if t.dim() == 1 and not t.is_floating_point():
            self._last_ids = out
        return out

    real_rows = rows

    @staticmethod
    def global_ids(ids: torch.Tensor, forward_batch) -> torch.Tensor:
        """The decoder rows' DP-wide ids, gathered like core's forward start."""
        from sglang.srt.layers.dp_attention import (
            dp_gather_replicate,
            get_global_dp_buffer_len,
        )
        from sglang.srt.layers.moe import get_moe_a2a_backend
        from sglang.srt.runtime_context import get_parallel

        if get_parallel().attn_dp_size <= 1 or not get_moe_a2a_backend().is_none():
            return ids
        out = torch.empty(
            (get_global_dp_buffer_len(), 1), dtype=ids.dtype, device=ids.device
        )
        dp_gather_replicate(out, ids[:, None].clone(), forward_batch)
        return out.squeeze(-1)


def tail_at_source_enabled() -> bool:
    """SGLANG_TPU_DSV41_TAIL_AT_SOURCE: the decoder tail starts at the last
    kv_source layer, as core starts it."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_TAIL_AT_SOURCE.get())


def decoder_tail_start(config) -> int:
    """First decoder-tail layer: the last kv_source layer under
    SGLANG_TPU_DSV41_TAIL_AT_SOURCE, else the layer after it. Matches the model's
    late_layer_start once start_tail_after_last_source has run."""
    last = max(config.kv_source_layer_ids or (0,))
    return last if tail_at_source_enabled() else last + 1


_LOGGED_TAIL_AT_SOURCE: set = set()


def _log_tail_at_source(late_layer_start: int, write_all_rows: str) -> None:
    # Once per (layer, site); skipped under Dynamo, where the set update and the
    # logger call would be traced side effects (as output_projection._log_engagement).
    is_dynamo_compiling = getattr(torch.compiler, "is_dynamo_compiling", None)
    if is_dynamo_compiling is not None and is_dynamo_compiling():
        return
    key = (late_layer_start, write_all_rows)
    if key in _LOGGED_TAIL_AT_SOURCE:
        return
    _LOGGED_TAIL_AT_SOURCE.add(key)
    import logging

    logging.getLogger(__name__).info(
        "[dsv41][tail_at_source] late_layer_start=%d write_all_rows=%s",
        late_layer_start,
        write_all_rows,
    )


def start_tail_after_last_source(result, model, *args, **kwargs) -> None:
    """AFTER DeepseekV4Model.__init__: start the decoder tail after the last
    kv_source layer. Core starts it at that layer and has the backend write its
    compressed KV for every row (write_tail_source_kv); by default this backend
    runs that layer on every row instead, so its main KV covers all of them.
    SGLANG_TPU_DSV41_TAIL_AT_SOURCE keeps core's boundary: the TPU backend's
    write_tail_source_kv writes the layer's main KV and index K for every row."""
    if not model.tail_writes_source_kv:
        return
    if tail_at_source_enabled():
        if not _HC_STATE_HOOK_REGISTERED:
            raise RuntimeError(
                "SGLANG_TPU_DSV41_TAIL_AT_SOURCE=1 needs the HcState.materialized hook "
                "(decoder_replay_sync._tail_at_source_hook_specs), registered at plugin "
                "load; set the env before the plugin loads"
            )
        _log_tail_at_source(model.late_layer_start, "core_tail_entry")
        return
    model.tail_writes_source_kv = False
    model.late_layer_start += 1


def lockstep_late_layer_dp_counts(
    original, forward_batch, local_late_rows, *, in_graph
):
    """AROUND late_layer_dp_counts: every DP rank runs the decoder layers on one
    shared row bucket (DSV41TPUAttnBackend.enter_late_layer_tail), so each rank's
    count is that bucket, with no exchange. Core still re-gathers the decoder
    rows' DP-wide ids (vision top-k reads them) with these counts."""
    from sglang.srt.runtime_context import get_parallel

    return [int(local_late_rows)] * get_parallel().attn_dp_size


def keep_backend_late_layer_dp(original, forward_batch, counts):
    """AROUND enter_late_layer_dp: the backend already switched the batch's DP
    layout to the decoder bucket (MAX_LEN). Core's SUM_LEN switch would send the
    decoder layers' DP gathers through the Triton memcpy; None skips its exit."""
    return None


def skip_empty_decoder(
    original,
    model,
    positions,
    hidden_states,
    forward_batch,
    input_ids,
    input_ids_global,
    capture_dspark,
    dspark_aux_hidden_states,
):
    """AROUND DeepseekV4Model._forward_layers_hc_pre_from_prev: when no DP rank
    keeps a decoder row (bucket 0), stop the layer loop at the first decoder
    layer. Every row's output is then unread (each request is mid-prompt), so
    the decoder layers and their MoE collectives are skipped on every rank
    together; the DSpark aux rows of skipped capture layers are zeros.

    SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT (``model.layer_split``, layer_split.py): the
    head runs the loop up to the cut (it stops before the decoder layers:
    late_layer_start >= the cut); the tail runs the skip below as the whole
    forward would, from the cut."""
    split = getattr(model, "layer_split", None)
    args = (
        model,
        positions,
        hidden_states,
        forward_batch,
        input_ids,
        input_ids_global,
        capture_dspark,
        dspark_aux_hidden_states,
    )
    if split is None:
        return _skip_empty_decoder(original, *args)
    from sglang_tpu.models.deepseek_v41 import layer_split as split_mod

    if split.phase == "head":
        return split_mod.run_head(original, model, split, *args[1:])
    return split_mod.run_tail(
        functools.partial(_skip_empty_decoder, original), model, split, *args[1:]
    )


def _skip_empty_decoder(
    original,
    model,
    positions,
    hidden_states,
    forward_batch,
    input_ids,
    input_ids_global,
    capture_dspark,
    dspark_aux_hidden_states,
):
    from sglang.srt.model_executor.forward_context import get_attn_backend

    start = getattr(model, "late_layer_start", None)
    if start is not None and getattr(model, "tail_writes_source_kv", False):
        capture = start in (getattr(model, "dspark_layers_to_capture", None) or ())
        _log_tail_at_source(start, f"dspark_capture_at_source={capture}")
    if start is None or not getattr(get_attn_backend(), "skips_decoder", False):
        return original(
            model,
            positions,
            hidden_states,
            forward_batch,
            input_ids,
            input_ids_global,
            capture_dspark,
            dspark_aux_hidden_states,
        )
    end = model.end_layer
    model.end_layer = min(end, start)
    write_source = getattr(model, "tail_writes_source_kv", False) and start < end
    captured = []
    backend = get_attn_backend()
    # The loop's last boundary still computes layer ``start``'s attention gates,
    # which nothing reads here; the fused boundaries skip that layer's gate
    # parameters (ops.mhc.gate_params), or lowering drops them as unread inputs and
    # direct_compile retains every model input.
    outer_stop = getattr(backend, "decoder_stop_layer", None)
    backend.decoder_stop_layer = start if start < end else None
    try:
        if write_source:
            out = _run_capturing_final_state(
                original,
                captured,
                model,
                positions,
                hidden_states,
                forward_batch,
                input_ids,
                input_ids_global,
                capture_dspark,
                dspark_aux_hidden_states,
            )
        else:
            out = original(
                model,
                positions,
                hidden_states,
                forward_batch,
                input_ids,
                input_ids_global,
                capture_dspark,
                dspark_aux_hidden_states,
            )
    finally:
        model.end_layer = end
        backend.decoder_stop_layer = outer_stop
    if write_source:
        # The tail starts at the last kv_source layer (TAIL_AT_SOURCE): core
        # writes that layer's compressed KV and index K for every row at the
        # tail entry, which this bucket never reaches. Write them here, from the
        # same combined input core would pass, or later steps read unwritten KV.
        write_source_kv_all_rows(model, start, captured, positions, forward_batch)
    if capture_dspark:
        rows = hidden_states.shape[0]
        width = hidden_states.shape[-1]
        for i in sorted(model.dspark_layers_to_capture):
            if start <= i < end:
                dspark_aux_hidden_states.append(hidden_states.new_zeros((rows, width)))
    return out


# Set when decoder_replay_sync registers record_final_hc_state (plugin load).
_HC_STATE_HOOK_REGISTERED = False


def record_final_hc_state(original, self, cfg):
    """AROUND deepseek_v4_mhc.HcState.materialized (registered under
    SGLANG_TPU_DSV41_TAIL_AT_SOURCE): while the active backend's capture slot is
    armed (skip_empty_decoder), keep the state the call returns. The layer loop's
    final call returns the state the next layer's attention combine reads,
    including a fused post's normed input, which the loop's returned residual
    and pre alone lose. Outside a forward (no context) it only forwards."""
    from sglang.srt.model_executor import forward_context

    out = original(self, cfg)
    context = forward_context._current
    slot = getattr(getattr(context, "attn_backend", None), "final_hc_state", None)
    if slot is not None:
        slot[:] = [out]
    return out


def _run_capturing_final_state(original, captured, model, *args):
    """Run the layer loop with the backend's capture slot armed into ``captured``
    (a backend attribute, not a module global: no STORE_GLOBAL in the forward)."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    backend.final_hc_state = captured
    try:
        return original(model, *args)
    finally:
        backend.final_hc_state = None


def write_source_kv_all_rows(model, layer_id, captured, positions, forward_batch):
    """The last kv_source layer's compressed KV and index K for every row, as core
    writes them at the tail entry (deepseek_v4 _forward_layers_hc_pre_from_prev)."""
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.models import deepseek_v4_mhc as mhc

    if not captured:
        raise RuntimeError(
            f"TAIL_AT_SOURCE: no layer state before layer {layer_id} to write its KV "
            "(is the HcState.materialized hook registered?)"
        )
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )

    # Core writes the source KV through the bcg_ eager break inside a captured
    # prefill graph; TPU decoder replay never runs one (check_tpu_dsv41_decoder_replay
    # refuses the prefill CUDA graph), so the direct backend call is the only path.
    assert not is_in_breakable_cuda_graph(), (
        "TAIL_AT_SOURCE bucket-0 write inside a captured prefill graph"
    )
    source = model.layers[layer_id]
    x = mhc.combine(source.attn_hc, captured[0])
    backend = get_attn_backend()
    backend.write_tail_source_kv(
        layer=source.self_attn, x=x, positions=positions, forward_batch=forward_batch
    )
    # No tail pass of the layer follows in this bucket.
    backend.tail_source_kv_layer_id = None
    # A DSpark capture at this layer now reads zeros on non-tail rows (as for
    # every decoder layer); logged so the draft's target layers can be checked.
    _log_tail_at_source(layer_id, "bucket0_fast_path")


def tail_gather_scatter_enabled() -> bool:
    """SGLANG_TPU_DSV41_TAIL_GATHER_SCATTER (default on): the decoder rows return
    to the full layout by a gather over a host-built inverse map; 0 scatters."""
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_DSV41_TAIL_GATHER_SCATTER.get()


def tail_inverse_rows(
    gather: torch.Tensor, num_real: int, num_tokens: int
) -> torch.Tensor:
    """[num_tokens] int32: the decoder row of each full-batch row, -1 if none.
    Only the ``num_real`` real decoder rows map back; padding rows map nowhere."""
    inverse = torch.full((num_tokens,), -1, dtype=torch.int32)
    real = gather[:num_real].to(torch.int64)
    inverse[real] = torch.arange(num_real, dtype=torch.int32)
    return inverse


def _scatter_zeroed(tail: "DecoderTail", rows: torch.Tensor, num_tokens: int):
    """The decoder rows back in the full layout; rows the decoder skipped are
    zeros. With the inverse map this is a gather (padding rows are dropped);
    without it a scatter, where padding rows land on one row the decoder does
    not keep."""
    inverse = tail.inverse
    if inverse is not None:
        # A gather, not a scatter: every full-batch row takes its decoder row, or
        # zero where the decoder skipped it (rows padding gathered from included).
        keep = (inverse >= 0).reshape(-1, *([1] * (rows.dim() - 1)))
        taken = rows.index_select(0, inverse.clamp(min=0).to(torch.int64))
        return torch.where(keep, taken, torch.zeros_like(taken))
    full = rows.new_zeros((num_tokens, *rows.shape[1:]))
    full[tail.token_indices] = rows[: tail.token_indices.shape[0]]
    return full


def scatter_decoder_rows(original, *args, **kwargs):
    """AROUND deepseek_v4._scatter_tail_rows: a DecoderTail's full layout starts
    zeroed. Under the ``prompt`` rule a chunk may keep no decoder rows, yet the
    logits processor still reads its last row (the sample is discarded later),
    so every row it can read must be defined. Other tails go to core unchanged."""
    tail = kwargs["tail"] if "tail" in kwargs else args[0]
    if not isinstance(tail, DecoderTail):
        return original(*args, **kwargs)
    rows = kwargs["rows"] if "rows" in kwargs else args[1]
    num_tokens = kwargs["num_tokens"] if "num_tokens" in kwargs else args[2]
    return _scatter_zeroed(tail, rows, num_tokens)


class FullLayoutTail:
    """What DeepseekV4ForCausalLM's compact-tail branch reads once
    ``scatter_dspark_capture`` put the rows back in the full layout: the
    identity (the batch's own rows and extend lengths)."""

    token_indices = None
    global_token_indices = None
    real_rows_count = None

    def __init__(self, forward_batch):
        self.extend_seq_lens = forward_batch.extend_seq_lens
        self.extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu

    def rows(self, t):
        return t


@contextlib.contextmanager
def _model_forward(backend):
    """Mark ``backend`` as inside a model forward, where core reads its tail."""
    outer = backend.in_model_forward
    backend.in_model_forward = True
    try:
        yield
    finally:
        backend.in_model_forward = outer


def scatter_dspark_capture(
    original, model, input_ids, positions, forward_batch, *args, **kwargs
):
    """AROUND DeepseekV4Model.forward: under DSpark capture core returns the
    hidden, pre-head and aux rows in the tail layout (its compact rebuild in the
    causal-LM head expects a tail without padding); a DecoderTail is padded to a
    compiled bucket, so put them back in the full layout here and have the head
    read its compact-tail branch as the identity (``FullLayoutTail``)."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    split = getattr(model, "layer_split", None)
    with _model_forward(get_attn_backend()):
        if split is not None and split.phase == "head":
            # The head program ends at the cut; the tail scatters its captures.
            return original(model, input_ids, positions, forward_batch, *args, **kwargs)
        if split is not None:
            from sglang_tpu.models.deepseek_v41 import layer_split as split_mod

            original = functools.partial(split_mod.tail_prelude, original)
        return _scatter_dspark_capture(
            original, model, input_ids, positions, forward_batch, *args, **kwargs
        )


def _scatter_dspark_capture(
    original, model, input_ids, positions, forward_batch, *args, **kwargs
):
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    # The layer loop reads the real tail: never a previous forward's identity.
    if getattr(backend, "head_full_layout", None) is not None:
        backend.head_full_layout = None
    out = original(model, input_ids, positions, forward_batch, *args, **kwargs)
    if getattr(model, "dspark_layers_to_capture", None) is None:
        return out
    view = getattr(backend, "tail_forward_metadata", None)
    tail = None if view is None else view.late_layer_tail
    # After this hook every DSpark capture is in the full layout (no tail, a
    # skipped decoder, or scattered back below): the head reads the identity.
    backend.head_full_layout = forward_batch
    if not isinstance(tail, DecoderTail):
        return out
    (hidden, pre_hc_head), aux = out
    num_tokens = input_ids.shape[0]
    # Core packs the captures into one [rows, K * hidden] tensor.
    if isinstance(aux, torch.Tensor):
        aux = _scatter_zeroed(tail, aux, num_tokens)
    else:
        aux = [_scatter_zeroed(tail, a, num_tokens) for a in aux]
    return (
        _scatter_zeroed(tail, hidden, num_tokens),
        _scatter_zeroed(tail, pre_hc_head, num_tokens),
    ), aux


def clear_full_layout_head(original, lm, *args, **kwargs):
    """AROUND DeepseekV4ForCausalLM.forward: the identity tail lasts one forward,
    and the backend reports a tail only inside it (``in_model_forward``)."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    try:
        with _model_forward(backend):
            return original(lm, *args, **kwargs)
    finally:
        if getattr(backend, "head_full_layout", None) is not None:
            backend.head_full_layout = None


class TailView(NamedTuple):
    """What core reads as ``attn_backend.tail_forward_metadata``."""

    late_layer_tail: Optional[DecoderTail]
