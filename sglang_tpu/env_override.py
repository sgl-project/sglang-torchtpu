# SPDX-License-Identifier: Apache-2.0
"""TPU env-var overrides.

Call ``apply_tpu_env_overrides()`` from TPU setup before ``torch_tpu`` is
imported. libtpu reads ``LIBTPU_INIT_ARGS`` at load time.
"""

from __future__ import annotations

import os

from sglang_tpu._logging import get_logger

logger = get_logger(__name__)

_LIBTPU_INIT_ARGS = "LIBTPU_INIT_ARGS"

# Append instead of setdefault so caller-supplied flags are preserved.
_SPARSE_CORE_OFFLOAD_OVERRIDES = (
    # TODO(wyzhang): drop after the torchtpu fix.
    # SparseCore offload for the all-reduce after embed lookup can return
    # wrong values inside compiled regions on TP=8 dense Qwen.
    "--xla_tpu_enable_sparse_core_collective_offload_all_reduce=false",
)

_ASSOCIATIVE_SCAN_OVERRIDES = (
    # TODO: drop once google-pytorch/torch_tpu#2898 is fixed.
    # libtpu >= 0.0.44 miscompiles `scan(..., is_associative=true)`, so every
    # cumulative op (cumsum/cumprod/cummax/cummin/logcumsumexp) silently returns
    # wrong values when the scanned length is not a multiple of 1024.
    "--xla_tpu_use_associative_scan_emitter=false",
)

_EXECUTABLE_METADATA_OVERRIDES = (
    # Original HLO is diagnostic state; serving uses the optimized executable.
    "--xla_tpu_save_original_hlo_module=false",
)

_VMEM_PREFETCH_OVERRIDES = (
    # TODO: drop once the XLA:TPU memory-space-assignment scheduling issue is
    # fixed. With more than one outstanding VMEM prefetch, sufficiently large
    # compiled programs (e.g. the full 36-layer gpt-oss forward at TP=8)
    # deadlock the device on their first execute when the KV pool is small:
    # every core enters the program and none completes. Serializing the
    # prefetches avoids the deadlock; memory-space assignment itself stays
    # enabled. Applied only for small explicit KV pools (see
    # apply_small_kv_pool_vmem_prefetch_override) so unaffected deployments
    # keep the default prefetch schedule bit-for-bit.
    "--xla_gf_vmem_max_outstanding_prefetches=1",
)

_PREFILL_CP_SPARSE_CORE_OVERRIDES = (
    # TODO(yinlin09): drop once libtpu is fixed. In the prefill context-parallel
    # forward, which all-gathers K/V on every layer, the SparseCore gather
    # offload returns wrong tokens on some prompts and the SparseCore
    # all-gather offload halts a SparseCore core. The wrong tokens and a
    # SparseCore halt here first appear in libtpu 0.0.46 and remain in 0.0.49.
    "--xla_tpu_offload_gather_to_sparsecore=false",
    "--xla_tpu_enable_sparse_core_collective_offload_all_gather=false",
)

_DECODE_CP_SPARSE_CORE_OVERRIDES = (
    # TODO(yinlin09): drop once libtpu is fixed. With decode context parallelism
    # the SparseCore all-gather offload returns a wrong first token after long
    # prompts (libtpu 0.0.47, 8192-token prefill bucket); every validated DCP run
    # also kept the SparseCore gather offload off.
    "--xla_tpu_offload_gather_to_sparsecore=false",
    "--xla_tpu_enable_sparse_core_collective_offload_all_gather=false",
)

# Smallest KV pool (in tokens) observed safe with the default prefetch depth
# on the largest supported dense stack (36-layer gpt-oss at TP=8): 4096 pages
# of 64 tokens. Pools at or above this never deadlocked; below it the first
# EXTEND execute hangs the device.
_VMEM_PREFETCH_SAFE_MIN_TOKENS = 4096 * 64
# At the smallest pools, 34 layers were clean while 36 hung; models below
# this layer count never deadlocked at any pool size and keep the default
# prefetch schedule.
_VMEM_PREFETCH_MIN_LAYERS = 35

# Run all-to-alls asynchronously; by default XLA:TPU runs them synchronously.
# Appended only for diffusion workers (multimodal_gen/worker.py).
ASYNC_ALL_TO_ALL_FLAGS = (
    "--xla_tpu_enable_async_all_to_all=true",
    "--xla_tpu_force_async_all_to_all=true",
)


_DEFAULT_OVERRIDES = (
    _SPARSE_CORE_OFFLOAD_OVERRIDES
    + _ASSOCIATIVE_SCAN_OVERRIDES
    + _EXECUTABLE_METADATA_OVERRIDES
)


def _flag_name(flag: str) -> str:
    return flag.split("=", 1)[0]


def _missing_libtpu_flags(flags: tuple[str, ...]) -> list[str]:
    existing_names = {
        _flag_name(f) for f in os.environ.get(_LIBTPU_INIT_ARGS, "").split()
    }
    return [f for f in flags if _flag_name(f) not in existing_names]


def _override_libtpu_flags(flags: tuple[str, ...]) -> list[str]:
    """Append ``flags`` to LIBTPU_INIT_ARGS; caller-supplied values win.

    A flag already present under the same name — even with a different
    value — is left untouched, so users can override any default here.
    """
    to_append = _missing_libtpu_flags(flags)
    if not to_append:
        return []

    existing = os.environ.get(_LIBTPU_INIT_ARGS, "")
    os.environ[_LIBTPU_INIT_ARGS] = f"{existing} {' '.join(to_append)}".strip()
    return to_append


def missing_tpu_env_overrides() -> list[str]:
    """The default override flags whose names LIBTPU_INIT_ARGS lacks."""
    return _missing_libtpu_flags(_DEFAULT_OVERRIDES)


def apply_tpu_env_overrides() -> None:
    """Apply TPU env overrides."""
    os.environ.setdefault("TORCH_TPU_ALLOW_LEGACY_DEVICE_APIS", "1")

    appended = _override_libtpu_flags(_DEFAULT_OVERRIDES)
    if appended:
        logger.info(
            "TPU env_override appended %d LIBTPU_INIT_ARGS flag(s): %s",
            len(appended),
            " ".join(appended),
        )
    else:
        logger.debug(
            "TPU env_override: LIBTPU_INIT_ARGS already has the override flags"
        )


def apply_small_kv_pool_vmem_prefetch_override(
    *, max_total_tokens: int | None, num_hidden_layers: int
) -> None:
    """Serialize VMEM prefetches when the deadlock conditions hold.

    Called with the resolved ``--max-total-tokens`` and the model's layer
    count before workers spawn, so they inherit the flags. A ``None`` or
    large pool — or a model below the measured layer threshold — leaves the
    default prefetch schedule untouched.
    """
    if max_total_tokens is None or max_total_tokens >= _VMEM_PREFETCH_SAFE_MIN_TOKENS:
        return
    if num_hidden_layers < _VMEM_PREFETCH_MIN_LAYERS:
        return
    appended = _override_libtpu_flags(_VMEM_PREFETCH_OVERRIDES)
    if appended:
        logger.info(
            "TPU env_override: KV pool of %d tokens is below %d; serializing "
            "VMEM prefetches (%s)",
            max_total_tokens,
            _VMEM_PREFETCH_SAFE_MIN_TOKENS,
            " ".join(appended),
        )


def apply_prefill_cp_sparse_core_override(*, attn_cp_size: int) -> None:
    """Turn off the SparseCore offloads that break prefill context parallelism.

    Called with the resolved ``--attn-cp-size`` before workers spawn, so they
    inherit the flags; without context parallelism the offloads keep the
    libtpu defaults.
    """
    if attn_cp_size <= 1:
        return
    appended = _override_libtpu_flags(_PREFILL_CP_SPARSE_CORE_OVERRIDES)
    if appended:
        logger.info(
            "TPU env_override: prefill context parallelism (--attn-cp-size %d); "
            "turning off SparseCore offloads (%s)",
            attn_cp_size,
            " ".join(appended),
        )


def apply_decode_cp_sparse_core_override(
    *, dcp_size: int, use_spmd_compile: bool = False
) -> None:
    """Turn off the SparseCore offloads that break decode context parallelism.

    Called with the resolved ``--dcp-size`` before workers spawn, so they
    inherit the flags; without decode context parallelism the offloads keep
    the libtpu defaults. Under ``--use-spmd-compile``, all TP ranks share one
    program so the SparseCore all-gather offload stays enabled.
    """
    if dcp_size <= 1:
        return
    flags = (
        tuple(
            f
            for f in _DECODE_CP_SPARSE_CORE_OVERRIDES
            if "collective_offload_all_gather" not in f
        )
        if use_spmd_compile
        else _DECODE_CP_SPARSE_CORE_OVERRIDES
    )
    appended = _override_libtpu_flags(flags)
    if appended:
        logger.info(
            "TPU env_override: decode context parallelism (--dcp-size %d); "
            "turning off SparseCore offloads (%s)",
            dcp_size,
            " ".join(appended),
        )
