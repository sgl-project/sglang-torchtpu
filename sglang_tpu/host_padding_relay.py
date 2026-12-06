"""Bucketed non-spec token relay with private destinations for padded rows."""

import torch

from sglang.srt.compilation.compiled_op import compiled_op
from sglang.srt.managers import overlap_utils
from sglang.srt.managers.overlap_utils import FutureMap


@compiled_op(spmd_safe=True)
def _overlay_direct_handoff_tokens(
    prev_values: torch.Tensor,
    gather_pos: torch.Tensor,
    cpu_overlay: torch.Tensor,
) -> torch.Tensor:
    """Gather surviving direct-handoff tokens and overlay CPU-admitted tokens in 1 op."""
    gathered = prev_values[gather_pos].to(cpu_overlay.dtype)
    return torch.where(cpu_overlay >= 0, cpu_overlay, gathered)


class HostPaddingFutureMap(FutureMap):
    _is_noop_publish = True

    def __init__(self, device, spec_algo, req_to_token_pool, *args, **kwargs):
        super().__init__(device, spec_algo, req_to_token_pool, *args, **kwargs)
        self.bucketer = req_to_token_pool._tpu_relay_bucketer
        # Distinct scratch destinations avoid duplicate-index scatter writes.
        # No scratch slot aliases a request, including the reserved request row 0.
        host_tokens = torch.zeros(
            self.req_pool_size + self.bucketer.max_val, dtype=torch.int64
        )
        if overlap_utils._DEBUG_ASSERT:
            host_tokens[: self.req_pool_size] = -1
        self.output_tokens_buf = host_tokens.to(device)
        from sglang_tpu.envs import envs as tpu_envs

        self._direct_handoff_enabled = tpu_envs.SGLANG_TPU_SPEC_DIRECT_HANDOFF.get()
        self._direct_handoff = None
        self._cpu_pending: dict[int, int] = {}
        self._ghost_indices_cache: dict[int, torch.Tensor] = {}

    def flush_direct_handoff(self) -> None:
        pending = self._direct_handoff
        if pending is not None:
            self._direct_handoff = None
            indices, values = pending
            padded_indices = self._indices(indices, len(values))
            self.output_tokens_buf.index_copy_(
                0, padded_indices, values.to(self.output_tokens_buf.dtype)
            )
        if self._cpu_pending:
            cpu_pending = self._cpu_pending
            self._cpu_pending = {}
            max_w = self.bucketer.max_val
            items = list(cpu_pending.items())
            for start in range(0, len(items), max_w):
                chunk = items[start : start + max_w]
                idx_t = torch.tensor([k for k, _ in chunk], dtype=torch.int64)
                width = self.bucketer.next_bucket(len(chunk))
                padded = torch.zeros(width, dtype=self.output_tokens_buf.dtype)
                for pos, (_, val) in enumerate(chunk):
                    padded[pos] = val
                values_dev = padded.to(self.device, non_blocking=True)
                self.output_tokens_buf.index_copy_(
                    0, self._indices(idx_t, width), values_dev
                )

    def _indices(self, indices, width):
        if indices.device.type != "cpu":
            raise ValueError("Bucketed relay requires host-owned request indices")
        if width < len(indices):
            raise ValueError("Relay values cannot have fewer rows than requests")
        base = self._ghost_indices_cache.get(width)
        if base is None:
            base = torch.arange(
                self.req_pool_size, self.req_pool_size + width, dtype=torch.int64
            )
            self._ghost_indices_cache[width] = base
        padded = base.clone()
        padded[: len(indices)].copy_(indices)
        return padded.to(self.device, non_blocking=True)

    def _store(self, buf, indices, values):
        if (
            self._direct_handoff_enabled
            and not overlap_utils._DEBUG_ASSERT
            and buf is self.output_tokens_buf
            and indices.device.type == "cpu"
        ):
            is_host_cpu_input = values.device.type == "cpu" and (
                torch.device(self.device).type != "cpu"
                or len(values) != self.bucketer.next_bucket(len(indices))
            )
            if is_host_cpu_input:
                for idx, val in zip(indices.tolist(), values.tolist()):
                    self._cpu_pending[idx] = val
                return
            if self._cpu_pending:
                for idx in indices.tolist():
                    self._cpu_pending.pop(idx, None)
            self.flush_direct_handoff()
            if (
                len(indices) > 0
                and len(values) == self.bucketer.next_bucket(len(indices))
            ):
                self._direct_handoff = (indices, values)
                return
            padded_indices = self._indices(indices, len(values))
            buf.index_copy_(0, padded_indices, values.to(buf.dtype))
            return

        self.flush_direct_handoff()
        if buf is not self.output_tokens_buf or indices.device.type != "cpu":
            return super()._store(buf, indices, values)
        if values.device.type == "cpu":
            width = self.bucketer.next_bucket(len(values))
            padded = values.new_zeros(width)
            padded[: len(values)].copy_(values)
            values = padded.to(self.device, non_blocking=True)
        # Supported padded sampling supplies a whole bucket. Other sampling
        # modes retain their live-size contract until their outputs are padded.
        padded_indices = self._indices(indices, len(values))
        buf.index_copy_(0, padded_indices, values.to(buf.dtype))

    def publish(self, future_indices, new_seq_lens, confidence=None):
        # Only spec batches read published lengths, and this map is non-spec;
        # skipping avoids per-step uploads of host-owned lengths.
        return

    def gather(self, indices):
        width = self.bucketer.next_bucket(len(indices))
        pending = self._direct_handoff
        if pending is not None:
            prev_indices, prev_values = pending
            if (
                not self._cpu_pending
                and len(prev_values) == width
                and (
                    prev_indices is indices
                    or (
                        len(prev_indices) == len(indices)
                        and torch.equal(prev_indices, indices)
                    )
                )
            ):
                self._direct_handoff = None
                return prev_values.to(self.output_tokens_buf.dtype)
            if (
                self._cpu_pending
                and self._direct_handoff_enabled
                and not overlap_utils._DEBUG_ASSERT
                and len(prev_values) == width
                and len(indices) > 0
            ):
                idx_list = indices.tolist()
                prev_pos_by_req = {
                    int(r): j for j, r in enumerate(prev_indices.tolist())
                }
                gather_pos = torch.zeros(width, dtype=torch.int64)
                cpu_overlay = torch.full(
                    (width,), -1, dtype=self.output_tokens_buf.dtype
                )
                cpu_overlay[len(idx_list) :] = 0
                can_fuse = True
                used_cpu_keys: list[int] = []
                for pos, r in enumerate(idx_list):
                    if r in self._cpu_pending:
                        val = self._cpu_pending[r]
                        if val < 0:
                            can_fuse = False
                            break
                        cpu_overlay[pos] = val
                        used_cpu_keys.append(r)
                    else:
                        j = prev_pos_by_req.get(r)
                        if j is None:
                            can_fuse = False
                            break
                        gather_pos[pos] = j
                if can_fuse:
                    self._direct_handoff = None
                    for r in used_cpu_keys:
                        self._cpu_pending.pop(r, None)
                    return _overlay_direct_handoff_tokens(
                        prev_values,
                        gather_pos.to(self.device, non_blocking=True),
                        cpu_overlay.to(self.device, non_blocking=True),
                    )
            self.flush_direct_handoff()
        elif (
            self._cpu_pending
            and self._direct_handoff_enabled
            and not overlap_utils._DEBUG_ASSERT
            and len(indices) > 0
        ):
            idx_list = indices.tolist()
            if all(idx in self._cpu_pending for idx in idx_list):
                padded = torch.zeros(width, dtype=self.output_tokens_buf.dtype)
                for pos, idx in enumerate(idx_list):
                    padded[pos] = self._cpu_pending.pop(idx)
                return padded.to(self.device, non_blocking=True)
            self.flush_direct_handoff()
        device_indices = self._indices(indices, width)
        tokens = self.output_tokens_buf[device_indices]
        if overlap_utils._DEBUG_ASSERT:
            # Mark the mask upload non-blocking to avoid a performance penalty.
            valid = (torch.arange(width) < len(indices)).to(
                self.device, non_blocking=True
            )
            tokens = torch.where(valid, tokens, 0)
            overlap_utils._assert_nonneg_and_invalidate(
                tokens, self.output_tokens_buf, device_indices
            )
        return tokens
