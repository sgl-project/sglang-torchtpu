"""Overlap state a TpuSpecWorker relays between decode steps; bucketed addressing is the plugin's."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import ClassVar

import torch

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.allocation import alloc_paged_token_slots_extend
from sglang.srt.mem_cache.allocation_sizing import page_aligned_decode_alloc_lens
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage, kv_storage_of
from sglang.srt.runtime_context import (
    get_server_args,
    get_spec,
    max_speculative_num_draft_tokens,
)
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.srt.speculative.spec_utils import (
    allocate_and_assign_decode_cache,
    assign_req_to_token_pool_func,
    get_last_loc,
)
from sglang_tpu.dflash_utils_tpu import gather_dflash_candidate_window
from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()
_logged: set = set()


def _lean_prepare() -> bool:
    """SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE, logged once per outcome."""
    used = tpu_envs.SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE.get()
    if used not in _logged:
        with _log_lock:
            if used not in _logged:
                _logged.add(used)
                logger.info(
                    "[dsv41] site=lean_prepare_decode used=%s why=%s",
                    used,
                    "python_ints_and_row_slices" if used else "env_off",
                )
    return used


_LEAN_VERIFY_WINDOW = None


def _lean_verify_window() -> bool:
    """SGLANG_TPU_DSV41_LEAN_VERIFY_WINDOW, read once, logged once."""
    global _LEAN_VERIFY_WINDOW
    if _LEAN_VERIFY_WINDOW is None:
        _LEAN_VERIFY_WINDOW = bool(tpu_envs.SGLANG_TPU_DSV41_LEAN_VERIFY_WINDOW.get())
        logger.info("[dsv41] site=lean_verify_window used=%s", _LEAN_VERIFY_WINDOW)
    return _LEAN_VERIFY_WINDOW


_alloc_host_only_logged: set = set()


def _decode_alloc_host_only() -> bool:
    """SGLANG_TPU_DSV41_DECODE_ALLOC_HOST_ONLY, logged once per outcome."""
    from sglang_tpu.envs import c4_host_tail_flag

    used = c4_host_tail_flag(tpu_envs.SGLANG_TPU_DSV41_DECODE_ALLOC_HOST_ONLY)
    if used not in _alloc_host_only_logged:
        with _log_lock:
            if used not in _alloc_host_only_logged:
                _alloc_host_only_logged.add(used)
                logger.info(
                    "[dsv41] site=decode_alloc_host_only used=%s why=%s",
                    used,
                    "return_host_and_row_slices" if used else "env_off",
                )
    return used


def _allocate_and_assign_decode_cache_host_only(
    *,
    tree_cache,
    req_to_token_pool,
    host_req_pool_indices: torch.Tensor,
    cur_kv_lens: list[int],
    nxt_kv_lens: list[int],
    cur_kv_lens_cpu: torch.Tensor,
    nxt_kv_lens_cpu: torch.Tensor,
    num_needed_tokens: int,
    batch_size: int,
) -> bool:
    """Host-only paged decode KV reservation for a host-resident req_to_token pool.

    Avoids the unused H2D upload of newly allocated token slots (return_host=True)
    and assigns contiguous CPU row slices directly into req_to_token. Returns True
    when handled, or False so the caller falls back to allocate_and_assign_decode_cache.
    """
    if (
        tree_cache is None
        or host_req_pool_indices is None
        or not req_to_token_pool.host_resident
    ):
        return False
    req_to_token = req_to_token_pool.req_to_token
    if req_to_token.device.type != "cpu":
        return False
    allocator = getattr(tree_cache, "token_to_kv_pool_allocator", None)
    tree_req_pool = getattr(tree_cache, "req_to_token_pool", None)
    if allocator is None or tree_req_pool is None or allocator.page_size <= 1:
        return False
    storage = kv_storage_of(tree_req_pool, allocator)
    if not isinstance(storage, StaticKVStorage):
        return False

    rows = host_req_pool_indices[:batch_size]
    if rows.device.type != "cpu":
        return False
    out_cache_loc_host = torch.empty(
        num_needed_tokens, dtype=torch.int32, device="cpu"
    )
    last_loc = get_last_loc(req_to_token, rows, cur_kv_lens_cpu)
    alloc_paged_token_slots_extend(
        tree_cache,
        cur_kv_lens_cpu,
        cur_kv_lens_cpu,
        nxt_kv_lens_cpu,
        nxt_kv_lens_cpu,
        last_loc,
        num_needed_tokens,
        out_cache_loc_host=out_cache_loc_host,
        return_host=True,
    )

    row_list = rows.tolist()
    num_rows, num_cols = req_to_token.shape
    total_assign = 0
    can_slice = (
        len(row_list) == batch_size
        and len(cur_kv_lens) == batch_size
        and len(nxt_kv_lens) == batch_size
    )
    if can_slice:
        for row, start, end in zip(row_list, cur_kv_lens, nxt_kv_lens):
            if not (0 <= row < num_rows and 0 <= start <= end <= num_cols):
                can_slice = False
                break
            total_assign += end - start
        if total_assign > out_cache_loc_host.numel():
            can_slice = False

    if can_slice:
        src = (
            out_cache_loc_host
            if out_cache_loc_host.dtype == req_to_token.dtype
            else out_cache_loc_host.to(req_to_token.dtype)
        )
        from sglang_tpu.envs import host_ceiling_cut_flag

        track_gen = (not req_to_token.is_inference()) and host_ceiling_cut_flag(
            tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_SLOT_CARRY
        )
        v_before = req_to_token._version if track_gen else -1
        crosses_page_start = False
        offset = 0
        for row, start, end in zip(row_list, cur_kv_lens, nxt_kv_lens):
            length = end - start
            if length > 0:
                if (start & 255) == 0 or (start >> 8) != ((end - 1) >> 8):
                    crosses_page_start = True
                req_to_token[row, start:end] = src[offset : offset + length]
                offset += length
        if track_gen:
            from sglang_tpu.models.deepseek_v41 import attention_backend as _dsv41_ab

            _dsv41_ab.note_req_to_token_write(
                req_to_token,
                v_before,
                req_to_token._version,
                crosses_page_start=crosses_page_start,
            )
    else:
        assign_req_to_token_pool_func(
            rows,
            req_to_token,
            cur_kv_lens_cpu,
            nxt_kv_lens_cpu,
            out_cache_loc_host,
            batch_size,
        )
    return True


# Row slices + stack cost grows per request on the host; the advanced-index
# gather is flat, so larger batches keep the gather.
_ROW_SLICE_MAX_BS = 4


def _candidate_window_rows(req_to_token, rows, starts, width):
    """gather_dflash_candidate_window from Python ints: one row slice per request,
    stacked into a fresh [bs, width] int64 tensor (never a view of the pool).
    None when any slice would leave the table (the gather then raises as before),
    and for batches above _ROW_SLICE_MAX_BS, where the gather is cheaper."""
    # Empty, mismatched, negative-width, off-host or large inputs take the gather.
    if (
        not rows
        or len(rows) > _ROW_SLICE_MAX_BS
        or len(rows) != len(starts)
        or width < 0
        or req_to_token.device.type != "cpu"
    ):
        return None
    num_rows, num_cols = req_to_token.shape
    for row, start in zip(rows, starts):
        if not (0 <= row < num_rows and 0 <= start and start + width <= num_cols):
            return None
    if len(rows) == 1 and _lean_verify_window():
        # One request: a [1, width] slice of the table, cast (or cloned) into a
        # fresh int64 tensor; same values, shape, dtype and ownership as the stack.
        row, start = rows[0], starts[0]
        window = req_to_token[row : row + 1, start : start + width]
        if window.dtype == torch.int64:
            return window.clone(memory_format=torch.contiguous_format)
        return window.to(torch.int64, memory_format=torch.contiguous_format)
    return torch.stack(
        [req_to_token[row, start : start + width] for row, start in zip(rows, starts)]
    ).to(torch.int64)


@dataclass
class HostPaddedDraftInput(SpecInput):
    """Draft state of one TpuSpecWorker step; algorithms subclass it with their draft seed.

    prepare_for_decode reserves 2 * (N + 1) KV slots past the committed length and
    plans the verify window on host from it, so the host length mirror stays one
    unread commit behind the device (tpu_host_seq_lens_is_committed).
    """

    SPEC_INPUT_TYPE: ClassVar[SpecInputType]
    # Per-request tensors a subclass relays; filter/merge slice them before FutureMap owns the rows.
    RELAYED_FIELDS: ClassVar[tuple[str, ...]] = ("bonus_tokens", "new_seq_lens")
    # Page-addressed attention can reserve KV without materializing token slots.
    needs_verify_cache_locs: ClassVar[bool] = True

    bonus_tokens: torch.Tensor
    new_seq_lens: torch.Tensor
    future_indices: torch.Tensor | None = None
    nxt_kv_lens_cpu: torch.Tensor | None = None
    nxt_kv_lens_sum: int | None = None
    tpu_host_seq_lens_is_committed: bool = False
    tpu_verify_cache_candidates: torch.Tensor | None = None
    tpu_committed_lens: torch.Tensor | None = None
    tpu_req_pool_indices: torch.Tensor | None = None
    tpu_verify_window_rows: int = 0
    # Device tensor read after the step's last KV write; the async result copy
    # copies it so the TPU KV free fence's copy_done covers every KV write.
    kv_fence_tail: torch.Tensor | None = None

    def __post_init__(self):
        super().__init__(spec_input_type=self.SPEC_INPUT_TYPE)
        self.num_tokens_per_req = 1
        self.num_tokens_for_logprob_per_req = 1

    def prepare_for_decode(self, batch: ScheduleBatch) -> None:
        bs = batch.batch_size()
        if bs == 0:
            return
        if not batch.req_to_token_pool.host_resident:
            raise RuntimeError("TpuSpecWorker needs a host-resident req_to_token pool.")
        batch.maybe_evict_swa()

        # Match EAGLE's relaxed penalty policy before the forward snapshot.
        if batch.sampling_info.penalizer_orchestrator.is_required:
            batch.cumulate_penalty_output_tokens()

        # The previous, not-yet-copied commit may be wider than the next step.
        # Reserve both windows at capacity so either adaptive transition fits.
        verify_window_rows = int(max_speculative_num_draft_tokens())
        cur_kv_lens, nxt_kv_lens, num_needed_tokens = page_aligned_decode_alloc_lens(
            batch.reqs,
            reserve=2 * verify_window_rows,
            page_size=batch.token_to_kv_pool_allocator.page_size,
        )
        nxt_kv_lens_cpu = torch.tensor(nxt_kv_lens, dtype=torch.int32)
        lean = _lean_prepare()
        # Reservations are page-aligned, so most steps need no new slot; then
        # the lookup, allocation and table write would all be empty.
        if num_needed_tokens > 0:
            cur_kv_lens_cpu = torch.tensor(cur_kv_lens, dtype=torch.int32)
            handled_host_only = (
                _decode_alloc_host_only()
                and _allocate_and_assign_decode_cache_host_only(
                    tree_cache=batch.tree_cache,
                    req_to_token_pool=batch.req_to_token_pool,
                    host_req_pool_indices=batch.req_pool_indices_cpu,
                    cur_kv_lens=cur_kv_lens,
                    nxt_kv_lens=nxt_kv_lens,
                    cur_kv_lens_cpu=cur_kv_lens_cpu,
                    nxt_kv_lens_cpu=nxt_kv_lens_cpu,
                    num_needed_tokens=num_needed_tokens,
                    batch_size=bs,
                )
            )
            if not handled_host_only:
                allocate_and_assign_decode_cache(
                    tree_cache=batch.tree_cache,
                    req_to_token_pool=batch.req_to_token_pool,
                    req_pool_indices=batch.req_pool_indices,
                    cur_kv_lens_cpu=cur_kv_lens_cpu,
                    nxt_kv_lens_cpu=nxt_kv_lens_cpu,
                    num_needed_tokens=num_needed_tokens,
                    batch_size=bs,
                    device=batch.device,
                    host_req_pool_indices=batch.req_pool_indices_cpu,
                )
        for req, nxt in zip(batch.reqs, nxt_kv_lens):
            req.kv.kv_allocated_len = max(req.kv.kv_allocated_len, nxt)
            req.decode_batch_idx += 1

        committed = [req.kv.kv_committed_len for req in batch.reqs]
        committed_lens_cpu = torch.tensor(committed, dtype=torch.int64)
        batch.seq_lens_cpu = committed_lens_cpu
        self.nxt_kv_lens_cpu = nxt_kv_lens_cpu
        if lean:
            # The same sums from the Python ints the tensors were built from.
            batch.seq_lens_sum = sum(committed)
            self.nxt_kv_lens_sum = sum(nxt_kv_lens)
        else:
            batch.seq_lens_sum = int(committed_lens_cpu.sum())
            self.nxt_kv_lens_sum = int(nxt_kv_lens_cpu.sum())
        self._plan_verify_window(
            batch,
            bs=bs,
            block_size=verify_window_rows,
            committed_lens_cpu=committed_lens_cpu,
            committed=committed if lean else None,
        )

    def _plan_verify_window(
        self,
        batch: ScheduleBatch,
        *,
        bs: int,
        block_size: int,
        committed_lens_cpu,
        committed: list[int] | None = None,
    ) -> None:
        # Kept on host: TpuSpecVerifyInput.from_batch uploads it at the forward's
        # bucket, which DP attention only fixes after this point.
        if not _verify_window_eligible(batch):
            self._drop_window()
            self.tpu_host_seq_lens_is_committed = False
            return
        # The 2 * block_size reservation above maps the whole window.
        if committed is not None:
            assert all(
                length + 2 * block_size <= req.kv.kv_allocated_len
                for length, req in zip(committed, batch.reqs)
            ), "TpuSpecWorker verify window needs two windows of reserved KV"
        else:
            assert all(
                int(committed_lens_cpu[i]) + 2 * block_size <= req.kv.kv_allocated_len
                for i, req in enumerate(batch.reqs)
            ), "TpuSpecWorker verify window needs two windows of reserved KV"
        req_pool_indices_cpu = batch.req_pool_indices_cpu[:bs].to(torch.int64)
        candidates = None
        if self.needs_verify_cache_locs and committed is not None:
            candidates = _candidate_window_rows(
                batch.req_to_token_pool.req_to_token,
                req_pool_indices_cpu.tolist(),
                committed,
                2 * block_size,
            )
        if candidates is None and self.needs_verify_cache_locs:
            candidates = gather_dflash_candidate_window(
                batch.req_to_token_pool.req_to_token,
                req_pool_indices_cpu,
                committed_lens_cpu,
                block_size,
            ).to(torch.int64)
        self.tpu_verify_cache_candidates = candidates
        self.tpu_committed_lens = committed_lens_cpu
        self.tpu_req_pool_indices = req_pool_indices_cpu
        self.tpu_verify_window_rows = block_size
        self.tpu_host_seq_lens_is_committed = True

    def _drop_window(self):
        # prepare_for_decode replans bucketed windows after composition changes.
        # Preserve the committed-base flag: the host lengths still lag the device.
        self.tpu_verify_cache_candidates = None
        self.tpu_committed_lens = None
        self.tpu_req_pool_indices = None
        self.tpu_verify_window_rows = 0

    def filter_batch(self, new_indices, new_indices_cpu=None, *, future_indices=None):
        self._drop_window()
        if self.nxt_kv_lens_cpu is not None:
            keep = new_indices_cpu if new_indices_cpu is not None else new_indices.cpu()
            self.nxt_kv_lens_cpu = self.nxt_kv_lens_cpu[keep]
            self.nxt_kv_lens_sum = int(self.nxt_kv_lens_cpu.sum())
        if future_indices is not None and self.future_indices is not None:
            self.future_indices = future_indices
            return
        if self.future_indices is not None:
            self.future_indices = self.future_indices[new_indices]
            return
        # A PD prefill without overlap keeps its seq_lens on host.
        keep_cpu = new_indices_cpu if new_indices_cpu is not None else new_indices.cpu()
        for name in self.RELAYED_FIELDS:
            value = getattr(self, name)
            if value is not None:
                setattr(
                    self,
                    name,
                    value[keep_cpu if value.device.type == "cpu" else new_indices],
                )

    def merge_batch(self, spec_info, *, future_indices=None):
        assert type(spec_info) is type(self), (type(self), type(spec_info))
        self._drop_window()
        if self.nxt_kv_lens_cpu is not None:
            assert spec_info.nxt_kv_lens_cpu is not None
            self.nxt_kv_lens_cpu = torch.cat(
                [self.nxt_kv_lens_cpu, spec_info.nxt_kv_lens_cpu]
            )
            self.nxt_kv_lens_sum = int(self.nxt_kv_lens_cpu.sum())
        elif spec_info.nxt_kv_lens_cpu is not None:
            self.nxt_kv_lens_cpu = spec_info.nxt_kv_lens_cpu
            self.nxt_kv_lens_sum = spec_info.nxt_kv_lens_sum
        self.tpu_host_seq_lens_is_committed &= spec_info.tpu_host_seq_lens_is_committed
        if future_indices is not None and self.future_indices is not None:
            assert spec_info.future_indices is not None
            self.future_indices = future_indices
            return
        if self.future_indices is not None:
            assert spec_info.future_indices is not None
            self.future_indices = torch.cat(
                [self.future_indices, spec_info.future_indices]
            )
            return
        for name in self.RELAYED_FIELDS:
            left, right = getattr(self, name), getattr(spec_info, name)
            if left is None and right is None:
                continue
            if left is None or right is None:
                raise ValueError(f"Cannot merge missing relay field {name}")
            setattr(self, name, torch.cat([left, right]))


def _verify_window_eligible(batch: ScheduleBatch) -> bool:
    # A verify commits at most one window, the single offset the plan enumerates.
    # Grammar truncation only shortens finished rows: they are filtered before
    # another window is planned, and the KV fence protects the in-flight step.
    # The compact draft cache maps its own window from host lengths.
    return (
        batch.enable_overlap
        and isinstance(batch.req_pool_indices_cpu, torch.Tensor)
        and get_spec().speculative_draft_window_size is None
        and (
            not batch.return_logprob
            # Use the worker's request capability even for draft inputs built
            # directly by the PD handoff, before the worker has run a step.
            or batch.spec_algorithm.create_worker(get_server_args()).supports_logprobs
        )
        and (
            not batch.has_grammar
            or batch.spec_algorithm.create_worker(get_server_args()).supports_grammar
        )
        and all(req.lora_id is None for req in batch.reqs)
    )
