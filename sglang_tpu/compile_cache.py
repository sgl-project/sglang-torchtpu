# SPDX-License-Identifier: Apache-2.0
"""Scope torch.compile caches to TPU compile inputs that FX graphs cannot see.

The AOTAutograd cache key covers the FX graph, the torch build and
``torch.compiler.config.cache_key_tag``. Pallas kernels are opaque custom ops
in that graph and libtpu compiles the executables, so the key misses kernel
bodies, env knobs read while tracing them, libtpu/XLA flags, the
jax/jaxlib/libtpu/torch_tpu stack and the chip. With a persistent
SGLANG_CACHE_DIR, a change to any of them would reload executables built
from the old code or flags. The functions below fold those inputs, and the
collective device assignment, into ``cache_key_tag``.

Not in the key: the Python bodies of sglang custom ops that torch_tpu lowers
from outside the hashed sources, such as the collectives in
distributed/parallel_state.py. After editing one, clear the cache.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
import re
from collections.abc import Iterable
from pathlib import Path

logger = logging.getLogger(__name__)

# The whole sglang_tpu package is hashed into the compile cache key. Every
# module that builds a Pallas/JAX kernel or patches JAX lowering must live in
# it (enforced by test_tpu_kernel_compile_cache_key.py), and so must the
# helpers kernels call while tracing (e.g. moe/int4_mode.py, which picks the
# INT4 MoE kernel variant). The whole package rather than a file list, so
# kernel helpers are covered too; an edit anywhere in it costs one recompile.
# Except these package directories: test harnesses that no serving process
# imports and that build no kernels (test_tpu_compile_cache_key_testing.py).
UNHASHED_PACKAGE_DIRS = frozenset({"testing"})

# Packages that trace, lower or compile the kernels. torch's own build is
# already part of the AOTAutograd key. flywheel-tpu holds the kernels of
# --attention-backend flywheel, outside the hashed sources.
_TPU_STACK_DISTRIBUTIONS = (
    "jax",
    "jaxlib",
    "libtpu",
    "libtpu-nightly",
    "torch_tpu",
    "flywheel-tpu",
)

# Flags torch_tpu, libtpu and XLA read when building executables: the set
# vllm-torchtpu hashes, plus the torch_tpu lowering switches in
# csrc/common/env_vars.h. Hashed verbatim, as torch_tpu and vllm-torchtpu do:
# a reordering costs one recompile, but two orders that set different final
# values can never share a key.
_COMPILER_FLAG_ENV_VARS = (
    "LIBTPU_INIT_ARGS",
    "TORCHTPU_STORAGE_AWARE_PLACEHOLDERS",
    "TORCH_TPU_INTERNAL_ENABLE_REASSOCIATE_NORM_WEIGHTS",
    "TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS",
    "TORCH_TPU_INTERNAL_SKINNY_SC_OFFLOAD",
    "TORCH_TPU_INTERNAL_SPLIT_RNG_STATE_UPDATE",
    "TORCH_TPU_INTERNAL_XLA_OPTIONS",
    "XLA_FLAGS",
)

# envs fields read in the hashed sources that change no compiled program;
# every other field read there joins the key. Flipping one of these would otherwise
# discard every cached executable (vllm-torchtpu keeps the same kind of list,
# _TPU_COMPILE_ENV_IGNORED).
_ENV_FIELDS_NOT_KEYED = frozenset(
    {
        # Compiles the same programs, in the background.
        "SGLANG_DIRECT_COMPILE_ASYNC",
        # Serving-time recompile monitor.
        "SGLANG_TPU_CHECK_RECOMPILATION",
        "SGLANG_TPU_CHECK_RECOMPILATION_SITES",
        # Host-side Dynamo guard evaluation stance after warmup; same executables.
        "SGLANG_TPU_DECODE_SKIP_GUARD_EVAL",
        # Host-side overlap decode prealloc deferral (scheduler-only; same executables).
        "SGLANG_TPU_DECODE_DEFER_PREALLOC",
        # Pallas export static-arg cardinality warning (diagnostic only).
        "SGLANG_TPU_PALLAS_EXPORT_STATIC_VARIANT_THRESHOLD",
        # PD KV transfer, on the host.
        "SGLANG_RAIDEN_DYNAMIC_HOST_STAGING",
        "SGLANG_RAIDEN_HOST_POOL_GB",
        "SGLANG_TPU_RAIDEN_STAGING_LAYERS",
        "SGLANG_RAIDEN_LISTENER_START_READ",
        "SGLANG_RAIDEN_LISTENER_SWEEP_INTERVAL_S",
        "SGLANG_RAIDEN_PIPELINE_TRANSFER",
        # PP chunk scheduling; the token buckets it picks are graph shapes.
        "SGLANG_TPU_PP_CHUNK_SLACK",
        "SGLANG_TPU_PP_CHUNK_SPREAD",
        "SGLANG_TPU_PP_CHUNK_TARGET_MS",
        "SGLANG_TPU_PP_DYNAMIC_CHUNKS",
        "SGLANG_TPU_PP_SKIP_BUCKETS",
        "SGLANG_TPU_PP_WAVE_TARGET_DECAY",
        "SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS",
        # PP buffered hand-off: host-side send/receive queue caps, KV reservation
        # floor, PP0 empty-slot pacing, and early transfer-vote polling; none
        # of these change compiled graphs.
        "SGLANG_TPU_PP_BUFFERED_SEND_DEPTH",
        "SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES",
        "SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES",
        "SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES",
        "SGLANG_TPU_PP_BUFFERED_EMPTY_SLOT_PACE_MS",
        "SGLANG_TPU_PP_EARLY_TRANSFER_POLL",
        # Profiler scope.
        "SGLANG_TPU_PROFILE_NUM_CHIPS",
        "SGLANG_TPU_PROFILE_NUM_SPARSE_CORES",
        "SGLANG_TPU_PROFILE_OPTIONS",
        "SGLANG_TPU_PROFILE_PYTHON_TRACER",
        # KV transfer timeout.
        "SGLANG_TPU_RAIDEN_DMA_TIMEOUT_S",
        # Multi-host discovery port, derived from --dist-init-addr per launch.
        "SGLANG_TPU_TOPOLOGY_BOOTSTRAP_PORT",
        # Which vision shapes are precompiled; each shape is in its graph.
        "SGLANG_TPU_VIT_MAX_PRECOMPILE_PATCHES",
        "SGLANG_TPU_VIT_NUM_PRECOMPILE_BUCKETS",
        "SGLANG_TPU_VIT_PRECOMPILE_SIZES",
        # Host-side radix tree implementation.
        "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND",
        "SGLANG_TPU_FAST_RADIX_MATCH",
        "SGLANG_TPU_FAST_RADIX_MATCH_V3",
        # Host-side extend KV allocation fast path (CPU metadata/pool only).
        "SGLANG_TPU_FAST_ALLOC_EXTEND",
        # Host-side HiCache async ready-count polling, lookahead, deferral, and
        # host-RAM compression transfer knobs (none affect compiled TPU graphs).
        "SGLANG_HICACHE_QUIET_SYNC_EVERY",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_BOOTSTRAP_EVICT_FRACTION",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_HOST_TOKENS",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_INFLIGHT",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_SLOT_HEADROOM",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_ON_DEFER_TICK",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_ISO_EXACT",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_COPACK_FIRST",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_LATE_DEBT_MS",
        "SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK",
        "SGLANG_TPU_HICACHE_DEFER_WHOLE_BATCH",
        "SGLANG_TPU_HICACHE_DEFER_MAX_STEPS",
        "SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS",
        "SGLANG_TPU_HICACHE_COMPRESS",
        "SGLANG_TPU_HICACHE_COMPRESS_SLOT_RATIO",
        "SGLANG_TPU_HICACHE_COMPRESS_STAGING_PAGES",
        "SGLANG_TPU_HICACHE_COMPRESS_THREADS",
        "SGLANG_TPU_HICACHE_COMPRESS_ORDERED_SLOTS",
        "SGLANG_TPU_HICACHE_COMPRESS_MAX_WAVE",
        # Host-side single-host P90-P50 interactivity Band-Pass pacing knobs
        # (scheduler-only; none affect compiled TPU graphs).
        "SGLANG_TPU_SINGLEHOST_P90_SHADOW",
        "SGLANG_TPU_SINGLEHOST_SHADOW_LOG_EVERY_STEPS",
        "SGLANG_TPU_SINGLEHOST_ISO_T_HI_MS",
        "SGLANG_TPU_SINGLEHOST_ISO_T_MID_MS",
        "SGLANG_TPU_SINGLEHOST_ISO_T_HARD_MS",
        "SGLANG_TPU_SINGLEHOST_ISO_MAX_WAIT_STEPS",
        "SGLANG_TPU_SINGLEHOST_ISO_AGED_CADENCE_STEPS",
        "SGLANG_TPU_SINGLEHOST_ISO_QUEUE_SLOPE_MS",
        "SGLANG_TPU_SINGLEHOST_ISO_SLACK_ALPHA",
        "SGLANG_TPU_SINGLEHOST_ISO_SRPT_WEIGHT",
        "SGLANG_TPU_SINGLEHOST_ISO_SRPT_REF_TOKENS",
        "SGLANG_TPU_SINGLEHOST_ISO_HBM_BONUS",
        "SGLANG_TPU_SINGLEHOST_ISO_CACHE_RATIO_BONUS",
        "SGLANG_TPU_SINGLEHOST_ISO_COPACK_FILTER",
        "SGLANG_TPU_SINGLEHOST_SCOPE_CHUNK_SHARER",
        "SGLANG_TPU_SINGLEHOST_STRATZ_DUTY_U",
        "SGLANG_TPU_SINGLEHOST_STRATZ_MIN_BS",
        "SGLANG_TPU_SINGLEHOST_STRATZ_REFILL_MIN_MS",
        "SGLANG_TPU_SINGLEHOST_STRATZ_FAST_DUTY_U",
        "SGLANG_TPU_SINGLEHOST_STRATZ_FAST_CEIL_MS",
        "SGLANG_TPU_SINGLEHOST_STRATZ_PARK_CREDIT_FRAC",
        "SGLANG_TPU_SINGLEHOST_PREFILL_TIMING_LOG",
        "SGLANG_TPU_SINGLEHOST_DEFER_H2D_DURING_DECODE",
        "SGLANG_TPU_SINGLEHOST_KILL_SWITCH",
        "SGLANG_TPU_SINGLEHOST_DEC_KV_MS_PER_MTOK",
        "SGLANG_TPU_SINGLEHOST_DEC_SCALE",
        "SGLANG_TPU_SINGLEHOST_DEC_LINEAR_COEFFS",
        "SGLANG_TPU_SINGLEHOST_PRE_SCALE",
        "SGLANG_TPU_SINGLEHOST_PRE_ATTN_MS_PER_PAIR",
        # The MiniMax-H3 DiT megakernel (multimodal_gen/minimax_h3/megakernel/hook.py):
        # its op runs eagerly (torch.compile is refused with it), and torch_tpu
        # keys the op's executable by its program, not by these flags.
        "SGLANG_TPU_ENABLE_H3_MEGAKERNEL",
        "SGLANG_TPU_OPT_H3_MEGAKERNEL_IMAGE_SPAN_Q_TILES",
        "SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS",
        "SGLANG_TPU_OPT_H3_MEGAKERNEL_SHARD_ADALN",
        "SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE",
        "SGLANG_TPU_OPT_H3_MEGAKERNEL_SUM_VOUCH",
        "SGLANG_TPU_OPT_H3_MEGAKERNEL_TILING",
        "SGLANG_TPU_OPT_H3_MEGAKERNEL_VOUCH",
        "SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV",
        "SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV_ONLINE",
        # Wan megakernel: the eager forward around the kernel (whose layout the
        # op name carries).
        "SGLANG_TPU_ENABLE_WAN_MEGAKERNEL",
        # Adaptive Hybrid PD Decode local-prefill admission thresholds (runtime
        # scheduling & precompile shape selection; individual compiled programs
        # are already keyed by their FX graph shapes).
        "SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL",
        "SGLANG_TPU_HYBRID_DECODE_T_LOCAL_MAX",
        "SGLANG_TPU_HYBRID_DECODE_B_BUSY_GUARD",
        "SGLANG_TPU_HYBRID_DECODE_T_BUSY_MAX",
        "SGLANG_TPU_HYBRID_DECODE_Q_LOCAL_MAX",
        "SGLANG_TPU_HYBRID_DECODE_P0_SPILL_INFLIGHT",
        "SGLANG_TPU_HYBRID_DECODE_T_COLD_MAX",
        "SGLANG_TPU_HYBRID_DECODE_LOG_EVERY",
    }
)

# No leading \b: it disables re's literal-prefix scan (10x slower here).
_ENV_FIELD_PATTERN = re.compile(rb"envs\.([A-Z][A-Z0-9_]*)")
_KERNEL_INPUTS_TAG_PREFIX = "tpu-kernel-inputs-v1:"
_PCI_DEVICES_DIR = Path("/sys/bus/pci/devices")
_GOOGLE_PCI_VENDOR_ID = "0x1ae0"
# Google mass storage (NVMe), network (gVNIC) and bridge devices are not TPU
# chips, and skipping them keeps hosts of one generation equal. Every other
# Google device keys the cache, so a TPU class not seen yet costs at most a miss.
_NON_TPU_PCI_CLASS_PREFIXES = ("0x01", "0x02", "0x06")


def add_tpu_rank_assignment_to_compile_cache_key() -> None:
    """Scope opaque collective executables to the live WORLD device assignment.

    Call after distributed initialization, before creating compile wrappers.
    Repeated calls from target and draft runners preserve the process-wide tag.
    Standalone compilation must call this explicitly if it bypasses TpuGraphRunner.
    Querying the native assignment avoids another WORLD collective.
    """
    import torch.distributed as dist
    from torch_tpu._internal.distributed.device_mesh import get_device_assignment

    world_size = dist.get_world_size()
    if world_size == 1:
        return
    rank_to_device = get_device_assignment()
    if (
        len(rank_to_device) != world_size
        or any(type(device) is not int or device < 0 for device in rank_to_device)
        or len(set(rank_to_device)) != world_size
    ):
        raise RuntimeError(f"Invalid TPU rank assignment: {rank_to_device}")

    # FX only sees the custom op/group name, not its compiled device ordering.
    assignment = {
        "rank": dist.get_rank(),
        "rank_to_device": rank_to_device,
        "topology": os.environ.get("TORCH_TPU_TOPOLOGY", ""),
    }
    digest = hashlib.sha256(json.dumps(assignment, sort_keys=True).encode()).hexdigest()
    tag = f"tpu-rank-assignment-v1:{digest}"
    if append_compile_cache_key_tag(tag):
        logger.info("TPU compile cache rank assignment: %s, tag=%s", assignment, tag)


def append_compile_cache_key_tag(tag: str) -> bool:
    """Append ``tag`` to ``cache_key_tag`` unless present; return whether it did."""
    import torch.compiler.config as compiler_config

    existing_tag = str(compiler_config.cache_key_tag or "")
    if tag in existing_tag.split("|"):
        return False
    compiler_config.cache_key_tag = f"{existing_tag}|{tag}" if existing_tag else tag
    return True


def add_tpu_kernel_inputs_to_compile_cache_key() -> None:
    """Fold the TPU kernel inputs FX graphs cannot see into the cache key.

    Call once per process after LIBTPU_INIT_ARGS is final and before the first
    compilation. A repeated call replaces this digest and keeps other tags.
    """
    import torch.compiler.config as compiler_config

    tag = _KERNEL_INPUTS_TAG_PREFIX + tpu_kernel_inputs_digest()
    existing_tag = str(compiler_config.cache_key_tag or "")
    kept = [
        t
        for t in (existing_tag.split("|") if existing_tag else ())
        if not t.startswith(_KERNEL_INPUTS_TAG_PREFIX)
    ]
    compiler_config.cache_key_tag = "|".join([*kept, tag])
    logger.info("TPU compile cache kernel inputs: tag=%s", tag)


def tpu_kernel_inputs_digest(package_root: Path | None = None) -> str:
    """Return a digest of the kernel inputs that the AOTAutograd key misses.

    Deterministic across processes and ranks for the same inputs: source paths
    are relative to the sglang_tpu package root, and every collection is sorted.
    """
    source_digest, env_fields = _scan_kernel_sources(kernel_source_roots(package_root))
    inputs = {
        "sources": source_digest,
        # Knobs such as SGLANG_TPU_FP8_MOE_FP32_SCALES change kernel bodies
        # inside the custom op, where the FX graph cannot see them.
        "env_fields": {
            name: _env_field_value(name)
            for name in env_fields
            if name not in _ENV_FIELDS_NOT_KEYED
        },
        "compiler_flags": {
            name: os.environ.get(name) for name in _COMPILER_FLAG_ENV_VARS
        },
        "distributions": {
            name: _distribution_version(name) for name in _TPU_STACK_DISTRIBUTIONS
        },
        # The chip Pallas kernels are tiled for and libtpu compiles for.
        "tpu_pci_device_ids": _tpu_pci_device_ids(),
    }
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def kernel_source_roots(
    package_root: Path | None = None,
) -> tuple[tuple[str, Path, tuple[str, ...]], ...]:
    """Return ``(label, root, relative paths)`` for each hashed source root."""
    if package_root is None:
        package_root = Path(__file__).resolve().parent
    package_paths = tuple(
        sorted(
            entry.name
            for entry in package_root.iterdir()
            if entry.name not in UNHASHED_PACKAGE_DIRS
        )
    )
    return (("sglang_tpu", package_root, package_paths),)


def _scan_kernel_sources(
    sources: Iterable[tuple[str, Path, Iterable[str]]],
) -> tuple[str, list[str]]:
    """Hash sources by labeled relative path and contents; collect ``envs`` reads."""
    hasher = hashlib.sha256()
    env_fields: set[str] = set()

    for label, source_root, relative_paths in sources:
        source_root = source_root.resolve()
        files = _iter_source_files(source_root / path for path in relative_paths)
        if not files:
            raise RuntimeError(f"No TPU kernel cache-key sources in {source_root}")

        for path in files:
            relative_path = (
                f"{label}/{path.relative_to(source_root).as_posix()}".encode()
            )
            contents = path.read_bytes()
            hasher.update(len(relative_path).to_bytes(8, "big"))
            hasher.update(relative_path)
            hasher.update(len(contents).to_bytes(8, "big"))
            hasher.update(contents)
            env_fields.update(
                name.decode() for name in _ENV_FIELD_PATTERN.findall(contents)
            )
    return hasher.hexdigest(), sorted(env_fields)


def _iter_source_files(source_paths: Iterable[Path]) -> list[Path]:
    """Return sorted unique Python source files."""
    files: set[Path] = set()
    for source_path in source_paths:
        if not source_path.exists():
            raise FileNotFoundError(f"TPU kernel source path not found: {source_path}")
        paths = source_path.rglob("*") if source_path.is_dir() else (source_path,)
        for path in paths:
            if path.is_file() and path.suffix == ".py":
                files.add(path)
    return sorted(files)


def _env_field_value(name: str) -> str | None:
    """Effective value of ``envs.<name>``, including a default changed in code."""
    from sglang.srt.environ import EnvField, envs
    from sglang_tpu.envs import envs as tpu_envs

    for registry in (envs, tpu_envs):
        field = getattr(registry, name, None)
        if isinstance(field, EnvField):
            return repr(field.get())
    return None


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _tpu_pci_device_ids() -> list[str]:
    """PCI device IDs of the TPU chips on this host; they name the generation.

    Read from sysfs like torch_tpu's get_tpu_device_name(), but without
    importing torch_tpu, which reserves the libtpu lockfile.
    """
    try:
        devices = list(_PCI_DEVICES_DIR.iterdir())
    except OSError:
        return []
    ids = set()
    for device in devices:
        try:
            vendor = (device / "vendor").read_text().strip()
            pci_class = (device / "class").read_text().strip()
            if vendor == _GOOGLE_PCI_VENDOR_ID and not pci_class.startswith(
                _NON_TPU_PCI_CLASS_PREFIXES
            ):
                ids.add((device / "device").read_text().strip())
        except OSError:
            continue
    return sorted(ids)


def initialize_jax_compile_cache() -> None:
    """Build JAX's persistent compilation cache now instead of on first compile."""
    from jax._src import compilation_cache

    compilation_cache._initialize_cache()
