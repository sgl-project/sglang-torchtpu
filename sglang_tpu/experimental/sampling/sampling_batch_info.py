"""Host-padded sampling metadata for the experimental TPU worker."""

from __future__ import annotations

import dataclasses
from typing import Callable

import msgspec
import torch

from sglang.srt.sampling.penaltylib import BatchedMinNewTokensPenalizer
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.utils.device import is_pin_memory_available
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.sampling.device_penalties import device_penalty_table
from sglang_tpu.experimental.sampling.host_penalties import (
    cumulate_token_rows,
    host_penalty_snapshots,
    new_output_tokens,
)

_PARAM_FILLS = {
    "temperatures": 1.0,
    "top_ps": 1.0,
    "top_ks": 1,
    "min_ps": 0.0,
    "sampling_seed": 0,
}


def is_host_padded(info) -> bool:
    return isinstance(info, HostPaddedSamplingInfo)


def _pad_host_rows(
    value: torch.Tensor, rows: int, fill: float, pin: bool
) -> torch.Tensor:
    out = torch.full((rows, *value.shape[1:]), fill, dtype=value.dtype, pin_memory=pin)
    out[: value.shape[0]] = value
    return out


class _DeviceBiasCache(msgspec.Struct):
    """Device copies of one host logit_bias tensor, by physical row count."""

    source: torch.Tensor | None = None
    by_rows: dict[int, torch.Tensor] = {}


@dataclasses.dataclass
class HostPaddedSamplingInfo(SamplingBatchInfo):
    host_pad_bs: Callable[[int], int] | None = None
    real_batch_size: int = 0
    # Shared with the per-forward copies (dataclasses.replace), so a static bias
    # uploads once per bucket. Filtering or merging replaces logit_bias, and
    # nothing writes a bias tensor after it is built, so identity marks a change.
    device_bias: _DeviceBiasCache = dataclasses.field(
        default_factory=_DeviceBiasCache, repr=False
    )
    # Per live row: how many of the request's output tokens its host penalizer
    # state has taken (SGLANG_TPU_SPEC_REQUEST_FEATURES).
    penalty_output_lens: list[int] = dataclasses.field(default_factory=list)
    # Set by the first decode preparation: penalties then come from the device
    # table (device_penalties.py) instead of a per-step host snapshot.
    decoding: bool = False
    # (additive, scaling): which device-table kinds a decode step applies.
    device_penalty_kinds: tuple[bool, bool] = (False, False)

    @classmethod
    def parameter_device(cls, batch):
        return "cpu"

    @classmethod
    def penalizer_device(cls, batch):
        # On the host, request features apply padded snapshots of the state.
        if tpu_envs.SGLANG_TPU_SPEC_REQUEST_FEATURES.get():
            return "cpu"
        return batch.device

    def adjusted_from_schedule_batch(self, batch, vocab_size):
        self.host_pad_bs = batch.host_pad_bs
        self.real_batch_size = len(batch.reqs)
        self._store_host_params(self._live_host_params(), self.real_batch_size)
        self._drop_unused_bias()
        # A new batch's penalizer rows start empty, a retracted request's too.
        self.penalty_output_lens = [0] * self.real_batch_size

    def __len__(self):
        return self.real_batch_size

    def filter_batch(self, keep_indices, keep_indices_device):
        if self.host_penalizers:
            keep_indices_device = torch.tensor(keep_indices, dtype=torch.int64)
        super().filter_batch(keep_indices, keep_indices_device)

    def adjusted_filter_batch(self, keep_indices, keep_indices_device):
        self._drop_unused_bias()
        self.penalty_output_lens = [self.penalty_output_lens[i] for i in keep_indices]

    def adjusted_merge_batch(self, other):
        assert isinstance(other, HostPaddedSamplingInfo)
        self.penalty_output_lens = self.penalty_output_lens + other.penalty_output_lens

    @property
    def host_penalizers(self) -> bool:
        """Whether the penalizers keep their state on the host (penalizer_device)."""
        return (
            self.penalizer_orchestrator is not None
            and tpu_envs.SGLANG_TPU_SPEC_REQUEST_FEATURES.get()
        )

    def cumulate_output_tokens(
        self, output_ids: list[list[int]], *, reqs: list, slots: list[int]
    ) -> None:
        """Feed each row's output tokens committed since the last call to its
        penalizers, and mirror the change into the device table (slots: the rows'
        req pool indices)."""
        orchestrator = self.penalizer_orchestrator
        below_min = _rows_below_min_new_tokens(orchestrator)
        rows, tokens = new_output_tokens(
            output_ids=output_ids, cumulated_lens=self.penalty_output_lens
        )
        if rows:
            cumulate_token_rows(orchestrator, rows=rows, tokens=tokens)
        table = device_penalty_table()
        if table is not None:
            table.sync(
                orchestrator=orchestrator,
                reqs=reqs,
                slots=slots,
                new_tokens=dict(zip(rows, tokens)),
                crossed_min=below_min - _rows_below_min_new_tokens(orchestrator),
            )

    def update_penalties(self):
        if not self.host_penalizers:
            return super().update_penalties()
        orchestrator = self.penalizer_orchestrator
        self.device_penalty_kinds = (False, False)
        if not orchestrator.is_required:
            self.acc_additive_penalties = self.acc_scaling_penalties = None
            return
        if self.decoding and device_penalty_table() is not None:
            # The device table holds every row; no host snapshot to build or upload.
            self.acc_additive_penalties = self.acc_scaling_penalties = None
            prepared = [p for p in orchestrator.penalizers.values() if p.is_prepared()]
            self.device_penalty_kinds = (
                any(not p.is_multiplicative for p in prepared),
                any(p.is_multiplicative for p in prepared),
            )
            return
        self.acc_additive_penalties, self.acc_scaling_penalties = (
            host_penalty_snapshots(
                self.penalizer_orchestrator,
                rows=len(self),
                vocab_size=self.vocab_size,
            )
        )

    def _drop_unused_bias(self) -> None:
        # Core builds a bias for logit_bias {} or zero values, and finished
        # biased requests leave zero rows: an all-zero bias would add nothing.
        if self.logit_bias is not None and not self.logit_bias.any():
            self.logit_bias = None
            self.device_bias.source, self.device_bias.by_rows = None, {}

    def device_logit_bias(self, rows: int) -> torch.Tensor | None:
        """Live bias rows on device at the forward's physical rows, neutral padding."""
        if self.logit_bias is None:
            return None
        cache = self.device_bias
        if cache.source is not self.logit_bias:
            cache.source, cache.by_rows = self.logit_bias, {}
        bias = cache.by_rows.get(rows)
        if bias is None:
            bias = self._upload_rows(self.logit_bias, rows, 0.0)
            cache.by_rows[rows] = bias
        return bias

    def device_penalties(
        self, rows: int, slots: torch.Tensor | None = None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """(additive, scaling) penalty rows on device at rows rows, neutral padding.

        A decode step gathers them from the device table at slots, its bucket's
        req pool indices; a prefill uploads its host snapshots.
        """
        use_additive, use_scaling = self.device_penalty_kinds
        if use_additive or use_scaling:
            assert slots is not None and slots.shape[0] == rows, (slots, rows)
            return device_penalty_table().gather(
                slots, additive=use_additive, scaling=use_scaling
            )
        additive, scaling = self.acc_additive_penalties, self.acc_scaling_penalties
        return (
            None if additive is None else self._upload_rows(additive, rows, 0.0),
            None if scaling is None else self._upload_rows(scaling, rows, 1.0),
        )

    def device_temperatures(self, rows: int) -> torch.Tensor:
        """[rows] temperatures on device, padded with 1.

        Starts from the bucket-padded params, never a [:live] cut: every tensor
        between the logits and the logprob programs must depend on the bucket only.
        """
        temperatures = self.temperatures.view(-1)
        if temperatures.shape[0] != rows:
            temperatures = _pad_host_rows(
                temperatures[: min(rows, temperatures.shape[0])],
                rows,
                1.0,
                is_pin_memory_available(self.device),
            )
        if temperatures.device.type != "cpu":
            return temperatures
        return temperatures.to(self.device, non_blocking=True)

    def _upload_rows(self, value: torch.Tensor, rows: int, fill: float) -> torch.Tensor:
        # Pinned: a pageable H2D is its own program, so serving would compile it.
        pin = is_pin_memory_available(self.device)
        padded = _pad_host_rows(value[: self.real_batch_size], rows, fill, pin)
        return padded.to(self.device, non_blocking=True)

    def _filter_params(self, keep_indices, keep_indices_device):
        keep = torch.tensor(keep_indices, dtype=torch.long)
        self._store_host_params(
            {name: value[keep] for name, value in self._live_host_params().items()},
            len(keep_indices),
        )

    def _merge_params(self, other):
        assert isinstance(other, HostPaddedSamplingInfo)
        other_live = other._live_host_params()
        self._store_host_params(
            {
                name: torch.cat([value, other_live[name]])
                for name, value in self._live_host_params().items()
            },
            len(self) + len(other),
        )

    def _live_host_params(self) -> dict[str, torch.Tensor]:
        return {
            name: value[: self.real_batch_size]
            for name in _PARAM_FILLS
            if (value := getattr(self, name)) is not None
        }

    def _store_host_params(
        self, live: dict[str, torch.Tensor], batch_size: int
    ) -> None:
        """Pad live host param rows to the bucket of batch_size, in place."""
        assert self.host_pad_bs is not None
        padded_bs = self.host_pad_bs(batch_size)
        pin = is_pin_memory_available(self.device)
        for name, value in live.items():
            fill = _PARAM_FILLS[name]
            setattr(self, name, _pad_host_rows(value, padded_bs, fill, pin))
        self.real_batch_size = batch_size

    def host_params_at(self, rows: int) -> dict[str, torch.Tensor]:
        """Host sampling params with exactly the selected bucket's rows."""
        if rows < self.real_batch_size:
            raise ValueError(
                f"sampling bucket {rows} is smaller than live batch {self.real_batch_size}"
            )
        return {
            name: (
                _pad_host_rows(value[: self.real_batch_size], rows, fill, False)
                if value.shape[0] != rows
                else value
            )
            for name, fill in _PARAM_FILLS.items()
            if (value := getattr(self, name)) is not None
        }

    def on_device(self) -> SamplingBatchInfo:
        """This info with the sampling param tensors on self.device; HOST_PADDED keeps its bucket rows."""
        moved = {
            name: value.to(self.device, non_blocking=True)
            for name in _PARAM_FILLS
            if (value := getattr(self, name)) is not None
        }
        return dataclasses.replace(self, **moved)


def _rows_below_min_new_tokens(orchestrator) -> set[int]:
    """Rows whose min_new_tokens still blocks their stop tokens."""
    for penalizer in orchestrator.penalizers.values():
        if (
            isinstance(penalizer, BatchedMinNewTokensPenalizer)
            and penalizer.is_prepared()
        ):
            below = penalizer.len_output_tokens[:, 0] < penalizer.min_new_tokens[:, 0]
            return set(below.nonzero().view(-1).tolist())
    return set()
