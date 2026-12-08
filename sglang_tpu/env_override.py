# SPDX-License-Identifier: Apache-2.0
"""TPU env-var overrides.

Call ``apply_tpu_env_overrides()`` from TPU setup before ``torch_tpu`` is
imported. libtpu reads ``LIBTPU_INIT_ARGS`` at load time.
"""

from __future__ import annotations

import os
import threading

from sglang_tpu._logging import get_logger

logger = get_logger(__name__)

_LIBTPU_INIT_ARGS = "LIBTPU_INIT_ARGS"

# Mirror legacy compilation-cache env vars to their renamed counterparts.
# TODO(wyzhang): Remove after the TorchTPU upgrade completes.
_COMPILATION_CACHE_ENV_RENAMES = (
    (
        "TORCH_TPU_INTERNAL_TIER2_COMPILATION_CACHE",
        "TORCH_TPU_TIER2_COMPILATION_CACHE",
    ),
    (
        "TORCH_TPU_INTERNAL_TIER3_COMPILATION_CACHE_ROOT",
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
    ),
)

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


def _flag_name(flag: str) -> str:
    return flag.split("=", 1)[0]


def _override_libtpu_flags(flags: tuple[str, ...]) -> list[str]:
    """Append ``flags`` to LIBTPU_INIT_ARGS; caller-supplied values win.

    A flag already present under the same name — even with a different
    value — is left untouched, so users can override any default here.
    """
    existing = os.environ.get(_LIBTPU_INIT_ARGS, "")
    existing_names = {_flag_name(f) for f in existing.split()}
    to_append = [f for f in flags if _flag_name(f) not in existing_names]
    if not to_append:
        return []

    os.environ[_LIBTPU_INIT_ARGS] = f"{existing} {' '.join(to_append)}".strip()
    return to_append


def _set_renamed_compilation_cache_envs() -> list[str]:
    added = []
    for old_name, new_name in _COMPILATION_CACHE_ENV_RENAMES:
        if old_name in os.environ and new_name not in os.environ:
            os.environ[new_name] = os.environ[old_name]
            added.append(new_name)
    return added


_FORI_REMAINDER_NEEDLE = "elif has_dynamic_remainder:"
_FORI_REMAINDER_FIX = "elif has_dynamic_remainder and unroll != 1:"
_FORI_LOCK = threading.Lock()


def _install_fori_no_remainder() -> tuple[str, bool]:
    """Install the edited lowering: ("" if in effect else why not, whether this
    call decided it). A decision is kept on the lowering module per original
    function, so repeated calls neither redo the work nor log again.

    Every step is guarded: an optional optimization must never fail startup.
    The function and the marker change only after the rebuilt function exists
    and still reads ``unroll``, so a renamed parameter can't fail at trace time.
    """
    try:
        import __future__

        import inspect
        import textwrap

        from jax._src.pallas.mosaic import lowering

        if getattr(lowering, "_sglang_tpu_fori_no_remainder", False):
            return "", False
        original = lowering._lower_jaxpr_to_for_loop
        failed = getattr(lowering, "_sglang_tpu_fori_failed", None)
        if failed is not None and failed[0] is original:
            return failed[1], False
    except Exception as error:  # noqa: BLE001 - JAX unavailable or moved
        return f"{type(error).__name__}: {error}"[:200], True
    try:
        lines, first_line = inspect.getsourcelines(original)
        source = textwrap.dedent("".join(lines))
        if source.count(_FORI_REMAINDER_NEEDLE) != 1:
            raise ValueError("lowering source changed")
        namespace: dict = {}
        exec(  # noqa: S102 - JAX's own function source, one guarded edit
            compile(
                # Leading newlines keep tracebacks on lowering.py's own lines.
                "\n" * (first_line - 1)
                + source.replace(_FORI_REMAINDER_NEEDLE, _FORI_REMAINDER_FIX),
                getattr(lowering, "__file__", None) or "<pallas mosaic lowering>",
                "exec",
                flags=__future__.annotations.compiler_flag,
                dont_inherit=True,
            ),
            lowering.__dict__,
            namespace,
        )
        rebuilt = namespace["_lower_jaxpr_to_for_loop"]
        if "unroll" not in rebuilt.__code__.co_varnames:
            raise ValueError("lowering no longer has an unroll local")
    except Exception as error:  # noqa: BLE001 - any failure leaves JAX untouched
        reason = f"{type(error).__name__}: {error}"[:200]
        lowering._sglang_tpu_fori_failed = (original, reason)
        return reason, True
    lowering._lower_jaxpr_to_for_loop = rebuilt
    lowering._sglang_tpu_fori_no_remainder = True
    return "", True


def apply_pallas_fori_no_remainder() -> bool:
    """SGLANG_TPU_PALLAS_FORI_NO_REMAINDER: drop the dead fori_loop remainder.

    JAX 0.11's Pallas Mosaic lowering (``_lower_jaxpr_to_for_loop``) emits a
    remainder ``scf.for`` for every dynamic-bound ``fori_loop``, also at
    ``unroll=1``, where the main loop covers every trip and the remainder runs
    zero times but carries a second copy of the body into the kernel. The
    function is re-built from its own source with the remainder gated on
    ``unroll != 1``; results are bit-identical. Must run before any Pallas
    kernel is traced: apply_tpu_env_overrides (every process) and the CPU
    export (pallas_export.tpu_info_for_cpu_export) call it; repeat calls are
    cheap and silent. Logs once and leaves JAX untouched if the source no
    longer matches (a JAX change). Returns whether the patch is in effect when
    the env is on; with the env off it returns False and touches nothing (an
    already-installed patch stays for the process lifetime).
    """
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_PALLAS_FORI_NO_REMAINDER.get():
        return False
    with _FORI_LOCK:
        reason, decided = _install_fori_no_remainder()
    if decided:
        logger.info(
            "[dsv41] site=pallas_fori_no_remainder used=%s pid=%d%s",
            not reason,
            os.getpid(),
            f" reason={reason}" if reason else "",
        )
    return not reason


def apply_tpu_env_overrides() -> None:
    """Apply TPU env overrides."""
    os.environ.setdefault("TORCH_TPU_ALLOW_LEGACY_DEVICE_APIS", "1")
    added = _set_renamed_compilation_cache_envs()
    if added:
        logger.info(
            "TPU env_override set renamed compilation-cache env var(s): %s",
            " ".join(added),
        )

    appended = _override_libtpu_flags(
        _SPARSE_CORE_OFFLOAD_OVERRIDES
        + _ASSOCIATIVE_SCAN_OVERRIDES
        + _EXECUTABLE_METADATA_OVERRIDES
    )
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
    # Last: env and LIBTPU flags are final before JAX is imported (env on only).
    apply_pallas_fori_no_remainder()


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


def apply_decode_cp_sparse_core_override(*, dcp_size: int) -> None:
    """Turn off the SparseCore offloads that break decode context parallelism.

    Called with the resolved ``--dcp-size`` before workers spawn, so they
    inherit the flags; without decode context parallelism the offloads keep
    the libtpu defaults.
    """
    if dcp_size <= 1:
        return
    appended = _override_libtpu_flags(_DECODE_CP_SPARSE_CORE_OVERRIDES)
    if appended:
        logger.info(
            "TPU env_override: decode context parallelism (--dcp-size %d); "
            "turning off SparseCore offloads (%s)",
            dcp_size,
            " ".join(appended),
        )
