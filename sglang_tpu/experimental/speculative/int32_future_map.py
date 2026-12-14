"""int32 FutureMap relay for the TPU spec worker without the relay pad
(SGLANG_TPU_DSV41_INT32_FUTURE_MAP, with SGLANG_TPU_DSV41_EAGER_INT32_INPUTS).

Under EAGER_INT32_INPUTS a decode step's new seq lens and bonus tokens are int32.
The scheduler's FutureMap keeps int64 buffers, so its publish / stash would cast
them back (one eager launch each per busy step) and its resolve gathers would
hand int64 rows to pad_state_rows. Int32SpecFutureMap keeps both relay buffers
int32: the stores' generic cast to the buffer dtype is then a no-op on decode
(an extend's int64 rows are cast, at the live request count, as the warmup's
scratch map builds them), and the resolve gathers return int32. Only the relayed
bonus tokens / seq lens change dtype: req_pool_indices, cache locs and the core
static-verify relay (POST_FOLD, refused here) stay int64.
"""

from __future__ import annotations

import torch

from sglang.srt.managers import overlap_utils
from sglang.srt.managers.overlap_utils import FutureMap
from sglang_tpu._logging import get_logger
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative.spec_utils import eager_int32

logger = get_logger(__name__)

# (used, why) outcomes already logged.
_logged: set[tuple[bool, str]] = set()


def _decision() -> tuple[bool, str]:
    if not tpu_envs.SGLANG_TPU_DSV41_INT32_FUTURE_MAP.get():
        return False, "flag_off"
    if tpu_envs.SGLANG_TPU_DSV41_RELAY_PAD.get():
        # The relay pad's PaddedSpecFutureMap is int32 already.
        return False, "relay_pad_on"
    if not eager_int32():
        return False, "eager_int32_off"
    return True, "installed"


def serves() -> bool:
    """Whether the scheduler's spec FutureMap is an Int32SpecFutureMap. Logged
    once per outcome."""
    used, why = _decision()
    if (used, why) not in _logged:
        _logged.add((used, why))
        logger.info("[dsv41] site=int32_future_map used=%s why=%s", used, why)
    return used


def future_map_int_dtype() -> torch.dtype:
    """Dtype of the (non relay pad) spec FutureMap's relay buffers."""
    return torch.int32 if serves() else torch.int64


def future_map_class() -> type[FutureMap]:
    """The (non relay pad) spec FutureMap class the scheduler serves; the worker's
    warmup scratch map is built from it so its stores and gathers compile the
    served forms."""
    return Int32SpecFutureMap if serves() else FutureMap


def _int32_like(buf: torch.Tensor) -> torch.Tensor:
    if overlap_utils._DEBUG_ASSERT:
        # FutureMap's poisoned init: every row is written before its first gather.
        return torch.full_like(buf, -1, dtype=torch.int32)
    return torch.empty_like(buf, dtype=torch.int32)


class Int32SpecFutureMap(FutureMap):
    int_dtype = torch.int32

    def __init__(self, device, spec_algo, req_to_token_pool, *args, **kwargs) -> None:
        super().__init__(device, spec_algo, req_to_token_pool, *args, **kwargs)
        if self._relay is not None:
            raise ValueError(
                "SGLANG_TPU_DSV41_INT32_FUTURE_MAP cannot adopt the int64 "
                "static-verify relay (SGLANG_OPT_DSV41_DSPARK_POST_FOLD)"
            )
        self.output_tokens_buf = _int32_like(self.output_tokens_buf)
        self.new_seq_lens_buf = _int32_like(self.new_seq_lens_buf)

    def resolve_seq_lens_cpu(self, batch, stream_ordered: bool = False) -> None:
        super().resolve_seq_lens_cpu(batch, stream_ordered=stream_ordered)
        host = batch.seq_lens_cpu
        if (
            isinstance(host, torch.Tensor)
            and host.device.type == "cpu"
            and host.dtype == torch.int32
        ):
            # The .cpu() fallback read the int32 buffer: host mirrors stay int64
            # (a host widening, no device launch).
            batch.seq_lens_cpu = host.to(torch.int64)


def _reset_for_tests() -> None:
    _logged.clear()
